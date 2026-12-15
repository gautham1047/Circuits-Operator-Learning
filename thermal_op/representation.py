"""Input and output representations of the thermal operator.

Physical model (steady state, 2D compact die model, SI units)
-------------------------------------------------------------
    -div(G grad theta) + h theta = q     in the die Omega = [0, L]^2 minus any cut-outs
     G d(theta)/dn = 0                   on the die edges (adiabatic sides)

    theta = T - T_amb        temperature rise                    [K]
    G = k * t                in-plane sheet conductance          [W/K]
    h                        vertical coupling to the heat sink  [W/(m^2 K)]
    q                        power density                       [W/m^2]

Grid convention
---------------
Every field is an (N, N) array of *cell-centred* values on a uniform grid over
the die. Index [iy, ix] is the cell whose centre is ((ix+0.5)/N, (iy+0.5)/N) * L.
Fields are piecewise constant per cell, which is exactly how the FEM solver sees
them, so material interfaces sit on cell edges.

Network-facing representation (dimensionless)
----------------------------------------------
Rescale x = L * x_hat so the die is always the unit square. Dividing the PDE by
G_REF * DT_REF / L^2 gives

    -div_hat(G_hat grad_hat theta_hat) + H_hat theta_hat = Q_hat

    G_hat     = G / G_REF
    H_hat     = h L^2 / G_REF
    Q_hat     = q L^2 / (G_REF DT_REF)
    theta_hat = theta / DT_REF

so the die size and thickness are absorbed into the fields and the network only
ever sees unit-square problems. The input tensor stacks

    0 mask      1 inside the die, 0 in cut-outs
    1 log_G     log(G_hat)   (log, because material contrast spans ~100x)
    2 log_H     log(H_hat)
    3 Q         Q_hat

and the output tensor is the single channel theta_hat. Every channel is 0
outside the mask. The reference scales are fixed constants (see constants.py),
not dataset statistics; a per-channel standardizer can still be fit on top
(see ChannelNormalizer).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .constants import DT_REF, G_REF

INPUT_CHANNELS = ("mask", "log_G", "log_H", "Q")
OUTPUT_CHANNELS = ("theta",)


@dataclass
class ThermalProblem:
    """One die: geometry + material + cooling + power, all on an (N, N) grid."""

    side: float                 # die side length L [m]
    thickness: float            # die thickness t [m]
    q: np.ndarray               # (N, N) power density [W/m^2]
    k: np.ndarray               # (N, N) in-plane conductivity [W/(m K)]
    h: np.ndarray               # (N, N) heat-sink coupling [W/(m^2 K)]
    mask: Optional[np.ndarray] = None   # (N, N) bool, True inside the die
    T_amb: float = 25.0         # ambient / heat-sink temperature [deg C]
    meta: dict = field(default_factory=dict)  # generator parameters, layout records

    def __post_init__(self):
        self.q = np.asarray(self.q, dtype=np.float64)
        self.k = np.asarray(self.k, dtype=np.float64)
        self.h = np.asarray(self.h, dtype=np.float64)
        n = self.q.shape[0]
        if self.q.shape != (n, n) or self.k.shape != (n, n) or self.h.shape != (n, n):
            raise ValueError("q, k, h must all be square arrays of the same shape")
        if self.mask is None:
            self.mask = np.ones((n, n), dtype=bool)
        self.mask = np.asarray(self.mask, dtype=bool)
        if np.any(self.k[self.mask] <= 0) or np.any(self.h[self.mask] <= 0):
            raise ValueError("k and h must be strictly positive inside the die")

    # --- basic geometry ------------------------------------------------------
    @property
    def n(self) -> int:
        return self.q.shape[0]

    @property
    def dx(self) -> float:
        return self.side / self.n

    @property
    def G(self) -> np.ndarray:
        return self.k * self.thickness

    def total_power(self) -> float:
        """Total dissipated power [W]."""
        return float(np.sum(self.q[self.mask]) * self.dx**2)

    def cell_centers(self) -> tuple[np.ndarray, np.ndarray]:
        """(X, Y) physical cell-centre coordinates, each (N, N)."""
        c = (np.arange(self.n) + 0.5) * self.dx
        return np.meshgrid(c, c, indexing="xy")

    # --- dimensionless fields (what the solver and the network use) ----------
    def nondim(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(G_hat, H_hat, Q_hat) on the unit square."""
        L2 = self.side**2
        return self.G / G_REF, self.h * L2 / G_REF, self.q * L2 / (G_REF * DT_REF)

    def to_network_input(self, dtype=np.float32) -> np.ndarray:
        """(C_in, N, N) tensor, channels in INPUT_CHANNELS order."""
        G_hat, H_hat, Q_hat = self.nondim()
        m = self.mask
        x = np.zeros((len(INPUT_CHANNELS), self.n, self.n), dtype=dtype)
        x[0] = m
        x[1][m] = np.log(G_hat[m])
        x[2][m] = np.log(H_hat[m])
        x[3][m] = Q_hat[m]
        return x


@dataclass
class ThermalSolution:
    """Temperature rise on the same (N, N) cell-centred grid as the problem."""

    theta: np.ndarray           # (N, N) T - T_amb at cell centres [K], 0 outside mask
    T_amb: float = 25.0
    info: dict = field(default_factory=dict)   # solver diagnostics

    @property
    def T(self) -> np.ndarray:
        return self.theta + self.T_amb

    def peak_rise(self) -> float:
        return float(self.theta.max())

    def to_network_target(self, dtype=np.float32) -> np.ndarray:
        """(C_out, N, N) tensor = theta / DT_REF."""
        return (self.theta / DT_REF).astype(dtype)[None]


def from_network_output(problem: ThermalProblem, y: np.ndarray, scale: float = 1.0) -> ThermalSolution:
    """Turn a network prediction of shape (1, N, N) or (N, N) back into Kelvin.
    `scale` is the per-sample power scale if the inputs were power-normalized
    (see dataset.to_network_arrays)."""
    y = np.asarray(y, dtype=np.float64).reshape(problem.n, problem.n)
    theta = np.where(problem.mask, y * scale * DT_REF, 0.0)
    return ThermalSolution(theta=theta, T_amb=problem.T_amb, info={"source": "network"})


class ChannelNormalizer:
    """Optional per-channel standardization fit on training data.

    The mask channel is left untouched; masked-out pixels are ignored in the
    statistics and kept at 0 after normalization.
    """

    def __init__(self, mean: np.ndarray, std: np.ndarray, skip=(0,)):
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)
        self.skip = tuple(skip)

    @classmethod
    def fit(cls, x: np.ndarray, mask: Optional[np.ndarray] = None, skip=(0,)):
        """x: (B, C, N, N). mask: (B, N, N) bool, defaults to all True."""
        B, C = x.shape[:2]
        if mask is None:
            mask = np.ones((B,) + x.shape[2:], dtype=bool)
        mean = np.zeros(C, np.float32)
        std = np.ones(C, np.float32)
        for c in range(C):
            if c in skip:
                continue
            v = x[:, c][mask]
            mean[c] = v.mean()
            std[c] = max(v.std(), 1e-8)
        return cls(mean, std, skip)

    def _shape(self, a, x):
        return a.reshape((1, -1) + (1,) * (x.ndim - 2)) if x.ndim == 4 else a.reshape((-1,) + (1,) * (x.ndim - 1))

    def encode(self, x: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
        out = (x - self._shape(self.mean, x)) / self._shape(self.std, x)
        for c in self.skip:
            out[..., c, :, :] = x[..., c, :, :]
        if mask is not None:
            out = out * np.expand_dims(mask, -3)
        return out

    def decode(self, x: np.ndarray) -> np.ndarray:
        out = x * self._shape(self.std, x) + self._shape(self.mean, x)
        for c in self.skip:
            out[..., c, :, :] = x[..., c, :, :]
        return out

    def state_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist(), "skip": list(self.skip)}

    @classmethod
    def from_state_dict(cls, d: dict):
        return cls(d["mean"], d["std"], d["skip"])

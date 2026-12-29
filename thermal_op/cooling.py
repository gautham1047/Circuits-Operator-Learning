"""Cooling conditions that vary across the die, for placement experiments.

Two mechanisms, both given as functions of position (x, y in [0, 1], origin at the die's lower-left):

    tim   multiplier on the TIM conductivity (worn or poorly bonded interface); changes the solver's matrix
    bg    temperature [K] added whatever the cells do (coolant that has warmed up along its path)

Temperature stays affine in power, theta = R P + bg, with R symmetric. A case is a set of package
overrides plus these two; `with_cooling` puts them in the params dict that SolverThermal reads.
Power density cannot see either one. LocalThermal can: it is the control that knows the cooling
but not lateral heat flow.
"""

from __future__ import annotations

import numpy as np
import torch

# Bare die under a liquid cold plate: a 1 mm copper plate barely wider than the die, no lid, no big sink.
LIDLESS = dict(t_spr=0.5e-3, side_spr=26e-3, t_sink=0.5e-3, side_sink=27e-3)
RAMP_K = 15.0                    # 300 W into about 0.29 l/min of water


def _step(x, at=0.4, width=0.05):
    return 1.0 / (1.0 + np.exp(-(x - at) / width))


CASES = {
    "reference": dict(),                                                              # lid, even cooling
    "worn-tim": dict(tim=lambda x, y: 0.25 + 0.75 * _step(x)),                        # lid, TIM 4x worse on the left 40%
    "lidless": dict(package=LIDLESS),
    "lidless-coolant": dict(package=LIDLESS, bg=lambda x, y: RAMP_K * x),             # coolant flows left to right
}


def with_cooling(params: dict, case: str) -> dict:
    c = CASES[case]
    r = params["side"] / 25e-3
    pkg = {k: v * r if k.startswith("side") else v for k, v in c.get("package", {}).items()}
    return {**params, **pkg, "cooling": case}


def cooling_maps(params: dict, n: int):
    """(tim multiplier or None, background or None) on the (n, n) die grid, rows = y."""
    c = CASES[params.get("cooling", "reference")]
    t = (np.arange(n) + 0.5) / n
    X, Y = np.meshgrid(t, t, indexing="xy")
    return tuple(np.broadcast_to(c[k](X, Y), (n, n)).astype(float) if k in c else None for k in ("tim", "bg"))


class LocalThermal:
    """Control: each bin's power density times its own vertical resistance, plus the background.
    Knows where cooling is bad, ignores heat moving sideways."""

    name = "local"

    def __init__(self, params: dict, n: int = 64):
        p, (tim, bg) = params, cooling_maps(params, n)
        r_tim = p["t_tim"] / (p["k_tim"] * (1.0 if tim is None else tim)) * np.ones((n, n))
        r = p["t_die"] / p["k_die"] + r_tim + (p["t_spr"] + p["t_sink"]) / 400.0 + p["r_convec"] * p["side"] ** 2
        self.r, self.bg = torch.from_numpy(r), torch.from_numpy(np.zeros((n, n)) if bg is None else bg)

    def __call__(self, q: torch.Tensor) -> torch.Tensor:
        return q * self.r.to(q) + self.bg.to(q)

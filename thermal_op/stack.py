"""Multi-layer (2.5D) finite-volume thermal model of a die in its package.

Layers are stacked top to bottom, e.g. die -> TIM -> heat spreader -> heat sink
-> ambient, like HotSpot's default package. Each layer is a sheet of given
thickness and conductivity covering a centred square (or the die outline).
Heat is injected into the first layer (the die); the last layer convects to
ambient through r_convec [K/W], shared out in proportion to cell area.

Lateral grid: the die is covered by the user's nx x ny cells; outside the die
the grid continues with geometrically growing cells out to the largest layer,
so the spreader and sink overhang is resolved instead of lumped. Every layer
uses the same lateral grid, masked to its own footprint.

Conductances (all in W/K):
  lateral, same layer: two half-cells in series  1 / (dx_i/(2 k_i t dy) + dx_j/(2 k_j t dy))
  vertical, between layers: two half-thicknesses 1 / (t_a/(2 k_a A) + t_b/(2 k_b A))
  sink to ambient: half sink thickness + r_convec * S_sink^2 / A

The steady system A T = P is symmetric positive definite (an M-matrix), and
`grad_smooth_max` returns exact adjoint gradients of a smooth peak temperature
with respect to every cell's power for one extra solve with the same factors.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


@dataclass
class Layer:
    name: str
    thickness: float            # m
    k: float                    # W/(m K); the die layer may override per cell
    side: float | None = None   # m, square footprint centred on the die; None = die outline


@dataclass
class Stack:
    layers: list                # top (die) first
    r_convec: float             # K/W, sink to ambient, whole sink

    @classmethod
    def hotspot_default(cls, t_chip=150e-6, k_chip=130.0):
        """HotSpot 6 example1 package: chip, TIM, Cu spreader, Cu sink, r_convec 0.1 K/W."""
        return cls(layers=[Layer("die", t_chip, k_chip),
                           Layer("tim", 20e-6, 4.0),
                           Layer("spreader", 1e-3, 400.0, side=0.03),
                           Layer("sink", 6.9e-3, 400.0, side=0.06)],
                   r_convec=0.1)


def refine_stack(stack: Stack, die: int = 4, spreader: int = 4, sink: int = 2, growth: float = 2.0) -> Stack:
    """Split the die, spreader and sink into sublayers, thinnest nearest the heat source.

    One node per layer (what HotSpot's grid model does too) treats each layer as
    isothermal through its thickness, which over-spreads heat in the thick copper and
    under-reads mm-scale temperature contrast by 25-30% against the 3D heat equation
    in the 25 mm test package (tests/test_stack.py). The default split recovers about
    two thirds of that gap for roughly four times the solve cost."""
    parts, out = {"die": die, "spreader": spreader, "sink": sink}, []
    for l in stack.layers:
        w = growth ** np.arange(parts.get(l.name, 1))
        out += [Layer(l.name if i == 0 else f"{l.name}_{i}", l.thickness * x, l.k, l.side)
                for i, x in enumerate(w / w.sum())]
    return Stack(out, stack.r_convec)


def _edges(die_len: float, n_die: int, outer: list, n_per_band: int, growth: float = 1.35):
    """Cell edges along one axis, centred at 0: uniform over the die, then
    geometrically growing bands out to each extent in `outer` (sorted)."""
    half = die_len / 2
    pos = list(np.linspace(-half, half, n_die + 1))
    right = [half]
    for ext in sorted(e / 2 for e in outer if e / 2 > half + 1e-12):
        start = right[-1]
        span = ext - start
        w = np.geomspace(1.0, growth ** (n_per_band - 1), n_per_band)
        w = w / w.sum() * span
        right += list(start + np.cumsum(w))
        right[-1] = ext
    right = right[1:]
    return np.array([-r for r in right[::-1]] + pos + right)


@dataclass
class StackModel:
    """Assembled model: build once per (stack, die size, grid), then solve many
    power maps against the same factorization."""

    stack: Stack
    die_w: float
    die_h: float
    nx: int
    ny: int
    k_die: np.ndarray | None = None     # (ny, nx) per-cell die conductivity, optional
    n_per_band: int = 10
    k_scale: dict | None = None         # layer name -> (ny, nx) conductivity multiplier under the die
    vertical: str = "upper"             # node at each layer's top surface (HotSpot); or "midplane" | "lower"
    _A: sp.csr_matrix = field(init=False, repr=False)

    def __post_init__(self):
        outs = sorted({l.side for l in self.stack.layers if l.side})    # layers may share a footprint
        self.xe = _edges(self.die_w, self.nx, outs, self.n_per_band)
        self.ye = _edges(self.die_h, self.ny, outs, self.n_per_band)
        self.dx, self.dy = np.diff(self.xe), np.diff(self.ye)
        self.xc, self.yc = (self.xe[:-1] + self.xe[1:]) / 2, (self.ye[:-1] + self.ye[1:]) / 2
        mx, my = len(self.dx), len(self.dy)
        # die block inside the full lateral grid
        self.ix0 = int(np.argmin(np.abs(self.xe + self.die_w / 2)))
        self.iy0 = int(np.argmin(np.abs(self.ye + self.die_h / 2)))
        X, Y = np.meshgrid(self.xc, self.yc, indexing="xy")
        DX, DY = np.meshgrid(self.dx, self.dy, indexing="xy")
        self.area = DX * DY

        masks, kmaps, idx, n = [], [], [], 0
        for li, layer in enumerate(self.stack.layers):
            if layer.side is None:
                m = (np.abs(X) < self.die_w / 2) & (np.abs(Y) < self.die_h / 2)
            else:
                m = (np.abs(X) < layer.side / 2) & (np.abs(Y) < layer.side / 2)
            kmap = np.full((my, mx), layer.k)
            if li == 0 and self.k_die is not None:
                kmap[self.iy0:self.iy0 + self.ny, self.ix0:self.ix0 + self.nx] = self.k_die
            if self.k_scale and layer.name in self.k_scale:
                kmap[self.iy0:self.iy0 + self.ny, self.ix0:self.ix0 + self.nx] *= self.k_scale[layer.name]
            ii = -np.ones((my, mx), dtype=np.int64)
            ii[m] = np.arange(n, n + int(m.sum()))
            n += int(m.sum())
            masks.append(m), kmaps.append(kmap), idx.append(ii)
        self.masks, self.kmaps, self.idx, self.n = masks, kmaps, idx, n

        rows, cols, vals = [], [], []
        diag = np.zeros(n)

        def couple(ia, ib, g):
            rows.extend([ia, ib]), cols.extend([ib, ia]), vals.extend([-g, -g])
            np.add.at(diag, ia, g), np.add.at(diag, ib, g)

        for li, layer in enumerate(self.stack.layers):
            m, k, ii, t = masks[li], kmaps[li], idx[li], layer.thickness
            # x-direction faces
            both = m[:, :-1] & m[:, 1:]
            dxa, dxb = DX[:, :-1][both], DX[:, 1:][both]
            dyf = DY[:, :-1][both]
            g = 1.0 / (dxa / (2 * k[:, :-1][both] * t * dyf) + dxb / (2 * k[:, 1:][both] * t * dyf))
            couple(ii[:, :-1][both], ii[:, 1:][both], g)
            # y-direction faces
            both = m[:-1, :] & m[1:, :]
            dya, dyb = DY[:-1, :][both], DY[1:, :][both]
            dxf = DX[:-1, :][both]
            g = 1.0 / (dya / (2 * k[:-1, :][both] * t * dxf) + dyb / (2 * k[1:, :][both] * t * dxf))
            couple(ii[:-1, :][both], ii[1:, :][both], g)
            # vertical to the layer below
            if li + 1 < len(self.stack.layers):
                lb = self.stack.layers[li + 1]
                both = m & masks[li + 1]
                A = self.area[both]
                ra = t / (k[both] * A)                              # through the upper layer
                rb = lb.thickness / (kmaps[li + 1][both] * A)       # through the lower layer
                g = 1.0 / {"midplane": (ra + rb) / 2, "upper": ra, "lower": rb}[self.vertical]
                couple(ii[both], idx[li + 1][both], g)
        # last layer to ambient
        sink = self.stack.layers[-1]
        m = masks[-1]
        A = self.area[m]
        S = sink.side if sink.side else max(self.die_w, self.die_h)
        r_sink = sink.thickness / (kmaps[-1][m] * A)
        r_sink = r_sink / 2 if self.vertical == "midplane" else r_sink
        g_amb = 1.0 / (r_sink + self.stack.r_convec * S * S / A)
        np.add.at(diag, idx[-1][m], g_amb)
        self.g_amb = g_amb

        rows.append(np.arange(n)), cols.append(np.arange(n)), vals.append(diag)
        self._A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                                shape=(n, n))
        # SPD, so a symmetric ordering without pivoting: same answer, 2.5x faster than the default
        self._lu = spla.splu(self._A.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                             options=dict(SymmetricMode=True))

    # ------------------------------------------------------------------ solve
    @property
    def A(self):
        return self._A

    def _rhs(self, power_die: np.ndarray) -> np.ndarray:
        """power_die: (ny, nx) watts per die cell -> right-hand side."""
        b = np.zeros(self.n)
        sl = (slice(self.iy0, self.iy0 + self.ny), slice(self.ix0, self.ix0 + self.nx))
        b[self.idx[0][sl].ravel()] = np.asarray(power_die, dtype=np.float64).ravel()
        return b

    def die_values(self, u: np.ndarray, layer: int = 0) -> np.ndarray:
        sl = (slice(self.iy0, self.iy0 + self.ny), slice(self.ix0, self.ix0 + self.nx))
        return u[self.idx[layer][sl]]

    def solve(self, power_die: np.ndarray) -> np.ndarray:
        """Temperature rise over ambient for every unknown (all layers)."""
        return self._lu.solve(self._rhs(power_die))

    def die_rise(self, power_die: np.ndarray, layer: int = 0) -> np.ndarray:
        return self.die_values(self.solve(power_die), layer)

    def grad_smooth_max(self, power_die: np.ndarray, beta: float = 2.0):
        """Smooth peak J = (1/beta) log sum exp(beta * theta) over die cells, and
        dJ/dP for every die cell's power [K/W], via one adjoint solve."""
        u = self.solve(power_die)
        th = self.die_values(u).ravel()
        mx = th.max()
        w = np.exp(beta * (th - mx))
        J = mx + np.log(w.sum()) / beta
        g_theta = np.zeros(self.n)
        sl = (slice(self.iy0, self.iy0 + self.ny), slice(self.ix0, self.ix0 + self.nx))
        g_theta[self.idx[0][sl].ravel()] = w / w.sum()
        lam = self._lu.solve(g_theta)          # A is symmetric: A^T lam = dJ/dtheta
        return J, self.die_values(lam).reshape(self.ny, self.nx)


def series_h(stack: Stack, die_w: float, die_h: float) -> float:
    """1D through-thickness coupling below the die [W/(m^2 K)], ignoring lateral
    spreading in the package: the crude h the single-sheet model would use."""
    r = sum(l.thickness / l.k for l in stack.layers[1:])
    r += stack.layers[0].thickness / (2 * stack.layers[0].k)
    S = stack.layers[-1].side or max(die_w, die_h)
    r += stack.r_convec * S * S
    return 1.0 / r

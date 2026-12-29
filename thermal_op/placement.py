"""Thermal objective for placement: from cell (or block) positions to peak
temperature, with gradients back to every x and y.

    positions, sizes, powers --PowerRaster--> power density q (N x N, W/m^2)
                             --backend-----> die temperature rise theta (K)
                             --smooth_peak-> J = (1/beta) log sum exp(beta theta)

Everything is a torch op, so a placer adds `weight * J` to its wirelength and
density terms and calls backward(). Two interchangeable backends:

* SolverThermal   exact: the HotSpot-matched StackModel. Forward is one sparse
                  solve; backward is one more (the operator P -> theta is
                  symmetric, A^T = A, so its adjoint is itself).
* OperatorThermal the trained FNO, evaluated through the power normalization
                  F(q) = mean(q) * f(q / mean(q)) exactly as in training; batched
                  on a GPU it is the fast path.

PowerRaster spreads each cell's power over the bins its footprint overlaps
(exact rectangle/bin overlap, as DREAMPlace's density op does). A cell smaller
than a bin is stretched to `min_bins` bins on a side with its power kept, so its
overlap - and so its gradient - changes smoothly as it moves instead of only
when it crosses a bin edge.

The rest of the module is a small block-level placer (weighted-average
wirelength, pairwise overlap, die boundary) used to try the objective on
industry-size dies without DREAMPlace.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

from .constants import DT_REF
from .cooling import cooling_maps
from .package import PARAM_NAMES, PARAM_REFS, Q_REF, make_stack
from .stack import StackModel, refine_stack


# --------------------------------------------------------------------------- power raster
class PowerRaster(torch.nn.Module):
    """Cells -> power density [W/m^2] on an n x n grid over a die `side` [m] wide.

    forward(x, y, w, h, p): centres x, y [m], sizes w, h [m], power p [W], all (k,).
    Power is conserved for cells inside the die; centres are not clamped here.
    """

    def __init__(self, side: float, n: int = 64, min_bins: float = 2 ** 0.5, chunk: int = 65536):
        super().__init__()
        self.side, self.n, self.chunk = float(side), int(n), int(chunk)
        self.d = self.side / self.n
        self.min_w = min_bins * self.d
        self.register_buffer("edges", torch.arange(n + 1, dtype=torch.float64) * self.d, persistent=False)

    def _overlap(self, c, size):
        lo, hi = (c - size / 2)[:, None], (c + size / 2)[:, None]
        e = self.edges.to(c)
        return torch.clamp(torch.minimum(hi, e[None, 1:]) - torch.maximum(lo, e[None, :-1]), min=0.0)

    def _dense(self, x, y, weff, heff, dens):
        q = x.new_zeros(self.n, self.n)
        for s in range(0, len(x), self.chunk):
            sl = slice(s, s + self.chunk)
            ox = self._overlap(x[sl], weff[sl])                      # (k, n) along x
            oy = self._overlap(y[sl], heff[sl])                      # (k, n) along y
            q = q + (oy * dens[sl, None]).T @ ox                     # rows = y, cols = x
        return q

    def _sparse(self, x, y, weff, heff, dens, span):
        """Cells at most (span - 1) bins wide: overlaps with `span` bins per axis only."""
        n, d = self.n, self.d
        q = x.new_zeros(n * n)
        offs = torch.arange(span, device=x.device)

        def axis(c, size):
            lo = c - size / 2
            i0 = torch.clamp(torch.floor(lo.detach() / d).long(), 0, n - 1)
            idx = torch.clamp(i0[:, None] + offs, max=n - 1)
            e0 = idx.to(c) * d
            ov = torch.clamp(torch.minimum((c + size / 2)[:, None], e0 + d) - torch.maximum(lo[:, None], e0), min=0.0)
            ov = ov * (i0[:, None] + offs <= n - 1)                # drop bins past the edge
            return idx, ov

        for s in range(0, len(x), self.chunk):
            sl = slice(s, s + self.chunk)
            ix, ox = axis(x[sl], weff[sl])
            iy, oy = axis(y[sl], heff[sl])
            val = (oy[:, :, None] * ox[:, None, :]) * dens[sl, None, None]
            flat = (iy[:, :, None] * n + ix[:, None, :]).reshape(-1)
            q = q.index_add(0, flat, val.reshape(-1))
        return q.reshape(n, n)

    def forward(self, x, y, w, h, p, span: int = 3):
        weff = torch.clamp(w, min=self.min_w)
        heff = torch.clamp(h, min=self.min_w)
        dens = p / (weff * heff)                                     # W/m^2 inside the footprint
        small = (weff <= (span - 1) * self.d) & (heff <= (span - 1) * self.d)
        q = x.new_zeros(self.n, self.n)
        if small.any():
            k = small.nonzero().squeeze(1)
            q = q + self._sparse(x[k], y[k], weff[k], heff[k], dens[k], span)
        if (~small).any():
            k = (~small).nonzero().squeeze(1)
            q = q + self._dense(x[k], y[k], weff[k], heff[k], dens[k])
        return q / self.d ** 2


# --------------------------------------------------------------------------- backends
class _StackSolve(torch.autograd.Function):
    @staticmethod
    def forward(ctx, power, model):
        ctx.model = model
        th = model.die_rise(power.detach().cpu().double().numpy())
        return torch.from_numpy(th).to(power)

    @staticmethod
    def backward(ctx, g):
        # theta = R P with R symmetric, so dL/dP = R dL/dtheta: one more solve
        gp = ctx.model.die_rise(g.detach().cpu().double().numpy())
        return torch.from_numpy(gp).to(g), None


def _with_background(theta, bg):
    return theta if bg is None else theta + torch.from_numpy(bg).to(theta)


class SolverThermal:
    """Exact backend. q [W/m^2] (n, n) -> theta [K] (n, n), differentiable."""

    name = "solver"

    def __init__(self, params: dict, n: int = 64, refine: bool = False):
        self.params, self.n = params, n
        side = params["side"]
        t0 = time.perf_counter()
        stack = make_stack(params)
        tim, self.bg = cooling_maps(params, n)
        self.model = StackModel(refine_stack(stack) if refine else stack, side, side, n, n,
                                k_scale=None if tim is None else {"tim": tim})
        self.build_s = time.perf_counter() - t0
        self.cell_area = (side / n) ** 2

    def __call__(self, q: torch.Tensor) -> torch.Tensor:
        return _with_background(_StackSolve.apply(q * self.cell_area, self.model), self.bg)

    def batch(self, qs: torch.Tensor) -> torch.Tensor:
        """(B, n, n) -> (B, n, n), no gradient: one back-substitution per map."""
        P = qs.detach().cpu().double().numpy() * self.cell_area
        return _with_background(torch.from_numpy(np.stack([self.model.die_rise(p) for p in P])).to(qs), self.bg)


class KernelThermal:
    """Exact backend from a precomputed kernel: theta = R P, with R the dense
    (n^2, n^2) table of K per W between die cells. Building R costs one solve per
    cell (about 12 s at n = 64 on 4 cores); after that a map and its gradient are
    two matrix-vector products. Same numbers as SolverThermal, to float32
    rounding; only valid for the package it was built for."""

    name = "kernel"

    def __init__(self, params: dict, n: int = 64, device="cpu", block: int = 256, refine: bool = False):
        self.params, self.n = params, n
        side = params["side"]
        t0 = time.perf_counter()
        stack = make_stack(params)
        tim, self.bg = cooling_maps(params, n)
        m = StackModel(refine_stack(stack) if refine else stack, side, side, n, n,
                       k_scale=None if tim is None else {"tim": tim})
        ids = m.die_values(np.arange(m.n)).ravel()                 # unknown number of each die cell
        R = np.empty((n * n, n * n), dtype=np.float32)
        for s in range(0, n * n, block):
            cols = ids[s:s + block]
            B = np.zeros((m.n, len(cols)))
            B[cols, np.arange(len(cols))] = 1.0
            R[:, s:s + block] = m._lu.solve(B)[ids]
        self.R = torch.from_numpy(R).to(device)
        self.build_s = time.perf_counter() - t0
        self.cell_area = (side / n) ** 2

    def __call__(self, q: torch.Tensor) -> torch.Tensor:
        P = (q * self.cell_area).reshape(-1).to(self.R)
        return _with_background((self.R @ P).reshape(self.n, self.n).to(q), self.bg)

    @torch.no_grad()
    def batch(self, qs: torch.Tensor) -> torch.Tensor:
        P = (qs * self.cell_area).reshape(len(qs), -1).to(self.R)
        return _with_background((P @ self.R.T).reshape(len(qs), self.n, self.n).to(qs), self.bg)


class PowerBlur:
    """Control, not a thermal model: returns the power density itself, optionally
    smoothed with a Gaussian of `sigma` [m] (edges reflect). It has no package and no
    units of kelvin; use it only where the map's scale cancels, as in
    ThermalInflation, to test whether the temperature map adds anything."""

    name = "power"

    def __init__(self, params: dict, n: int = 64, sigma: float = 0.0):
        d = params["side"] / n
        self.n, self.name = n, "power" if sigma <= 0 else f"power-blur-{sigma * 1e3:g}mm"
        i = torch.arange(n, dtype=torch.float64)
        if sigma <= 0:
            self.K = torch.eye(n, dtype=torch.float64)
        else:
            g = lambda x: torch.exp(-0.5 * (x * d / sigma) ** 2)
            K = sum(g(i[:, None] - s * i[None] - o) for s, o in
                    [(1, 2 * n * k) for k in range(-2, 3)] + [(-1, 2 * n * k - 1) for k in range(-2, 3)])
            self.K = K / K.sum(1, keepdim=True)

    def __call__(self, q: torch.Tensor) -> torch.Tensor:
        K = self.K.to(q)
        return K @ q @ K.T


class OperatorThermal:
    """FNO backend, through the same power normalization it was trained with."""

    name = "operator"

    def __init__(self, model: torch.nn.Module, params: dict, device="cpu"):
        self.net, self.device = model.to(device).eval(), device
        for prm in self.net.parameters():
            prm.requires_grad_(False)
        pv = np.log(np.array([params[k] for k in PARAM_NAMES]) / PARAM_REFS)
        self.pv = torch.tensor(pv, dtype=torch.float32, device=device)

    def __call__(self, q: torch.Tensor) -> torch.Tensor:
        from .train import build_inputs
        Q = (q / Q_REF).to(self.device, torch.float32)[None]           # (1, n, n)
        m = Q.mean()
        x = build_inputs(Q / m, self.pv[None])
        theta = self.net(x)[0, 0] * m * DT_REF
        return theta.to(q)

    @torch.no_grad()
    def batch(self, qs: torch.Tensor, chunk: int = 256) -> torch.Tensor:
        """(B, n, n) -> (B, n, n), no gradient, batched through the network."""
        from .train import build_inputs
        out = []
        for s in range(0, len(qs), chunk):
            Q = (qs[s:s + chunk] / Q_REF).to(self.device, torch.float32)
            m = Q.mean((1, 2), keepdim=True)
            x = build_inputs(Q / m, self.pv[None].expand(len(Q), -1))
            out.append((self.net(x)[:, 0] * m * DT_REF).to(qs.device, qs.dtype))
        return torch.cat(out)

    @classmethod
    def load(cls, path, params, device="cpu"):
        from .train import load_model
        return cls(load_model(path, device)[0], params, device)


def smooth_peak(theta: torch.Tensor, beta: float = 2.0) -> torch.Tensor:
    """(1/beta) log sum exp(beta theta): within log(n^2)/beta of the true peak, smooth."""
    return torch.logsumexp(beta * theta.reshape(-1), 0) / beta


# --------------------------------------------------------------------------- block placer
@dataclass
class Design:
    """Blocks on a square die. Fixed blocks (e.g. edge PHYs) keep their place."""
    names: list
    w: np.ndarray            # [m]
    h: np.ndarray
    power: np.ndarray        # [W]
    fixed: np.ndarray        # bool
    x0: np.ndarray           # initial / fixed centres [m]
    y0: np.ndarray
    nets: list               # list of block-index lists
    net_weight: np.ndarray
    side: float
    params: dict                       # package (PARAM_NAMES -> SI), params["side"] == side
    background_w_cm2: float = 2.0      # glue logic / leakage under everything

    @property
    def k(self):
        return len(self.names)


def net_tensors(nets, weight):
    """Nets padded to (n_nets, max_degree) index / mask tensors, plus weights."""
    deg = max(len(n) for n in nets)
    idx = torch.zeros(len(nets), deg, dtype=torch.long)
    mask = torch.zeros(len(nets), deg, dtype=torch.bool)
    for i, n in enumerate(nets):
        idx[i, :len(n)] = torch.tensor(n)
        mask[i, :len(n)] = True
    return idx, mask, torch.as_tensor(np.asarray(weight), dtype=torch.float64)


def wa_wirelength(x, y, idx, mask, weight, gamma):
    """Weighted-average wirelength (DREAMPlace/ePlace): a smooth HPWL, summed over nets."""
    tot = x.new_zeros(())
    for c in (x[idx], y[idx]):
        lo = torch.where(mask, c / gamma, -torch.inf)
        hi = torch.where(mask, -c / gamma, -torch.inf)
        cz = torch.where(mask, c, 0.0)
        span = (torch.softmax(lo, 1) * cz).sum(1) - (torch.softmax(hi, 1) * cz).sum(1)
        tot = tot + (weight.to(c) * span).sum()
    return tot


def hpwl(x, y, nets, weight):
    return float(sum(wt * (np.ptp(x[n]) + np.ptp(y[n])) for n, wt in zip(nets, weight)))


def pairwise_overlap(x, y, w, h):
    """Total pairwise rectangle overlap area [m^2] (each pair once)."""
    ox = torch.clamp(torch.minimum(x[:, None] + w[:, None] / 2, x[None] + w[None] / 2)
                     - torch.maximum(x[:, None] - w[:, None] / 2, x[None] - w[None] / 2), min=0)
    oy = torch.clamp(torch.minimum(y[:, None] + h[:, None] / 2, y[None] + h[None] / 2)
                     - torch.maximum(y[:, None] - h[:, None] / 2, y[None] - h[None] / 2), min=0)
    return torch.triu(ox * oy, 1).sum()


def legalize(design: "Design", x: np.ndarray, y: np.ndarray, step: float | None = None, max_r: int = 400):
    """Greedy macro legalizer: fixed blocks first, then movable ones by decreasing
    area, each moved to the nearest grid position (spiral search) where it overlaps
    nothing already placed and stays on the die."""
    side = design.side
    step = step or side / 500
    x, y = x.copy(), y.copy()
    order = list(np.flatnonzero(design.fixed)) + sorted(np.flatnonzero(~design.fixed),
                                                         key=lambda i: -design.w[i] * design.h[i])
    px, py, pw, ph = [], [], [], []
    for i in order:
        if not design.fixed[i]:
            wi, hi = design.w[i], design.h[i]
            for r in range(max_r):
                g = np.arange(-r, r + 1)
                ring = np.array([(a, b) for a in g for b in g if max(abs(a), abs(b)) == r]) if r else np.zeros((1, 2))
                cx = np.clip(x[i] + ring[:, 0] * step, wi / 2, side - wi / 2)
                cy = np.clip(y[i] + ring[:, 1] * step, hi / 2, side - hi / 2)
                if px:
                    P = np.array([px, py, pw, ph])
                    ox = np.minimum(cx[:, None] + wi / 2, P[0] + P[2] / 2) - np.maximum(cx[:, None] - wi / 2, P[0] - P[2] / 2)
                    oy = np.minimum(cy[:, None] + hi / 2, P[1] + P[3] / 2) - np.maximum(cy[:, None] - hi / 2, P[1] - P[3] / 2)
                    ok = ~((ox > 1e-12) & (oy > 1e-12)).any(1)
                else:
                    ok = np.ones(len(cx), bool)
                if ok.any():
                    d2 = (cx - x[i]) ** 2 + (cy - y[i]) ** 2
                    j = np.flatnonzero(ok)[np.argmin(d2[ok])]
                    x[i], y[i] = cx[j], cy[j]
                    break
            else:
                raise RuntimeError(f"could not legalize block {design.names[i]}")
        px.append(x[i]), py.append(y[i]), pw.append(design.w[i]), ph.append(design.h[i])
    return x, y


def power_map(design: Design, x, y, raster: PowerRaster):
    """Blocks plus a uniform background, (n, n) W/m^2."""
    t = lambda a: torch.as_tensor(a, dtype=x.dtype)
    q = raster(x, y, t(design.w), t(design.h), t(design.power))
    return q + design.background_w_cm2 * 1e4


def swap_refine(design: "Design", x: np.ndarray, y: np.ndarray, thermal, *, alpha_k_per_m: float = 10.0,
                beta: float = 2.0, n: int = 64, max_rounds: int = 50, min_gain_k: float = 0.02):
    """Thermal detailed placement: swap same-size movable blocks (legality is kept).

    Each round scores every candidate swap on  J(theta) + alpha * HPWL  [K] and
    applies the best one if it gains more than min_gain_k. Swapping blocks i and j
    of the same size changes the power map by (p_i - p_j) (U_j - U_i), with U_k the
    unit-power footprint at block k's position, so:

    * the exact solver (linear) needs only one solve per position, R U_k, and
      scores all swaps by superposition;
    * the operator scores all swapped maps in one batched call.
    """
    x, y = x.copy(), y.copy()
    raster = PowerRaster(design.side, n)
    t = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float64))
    mov = np.flatnonzero(~design.fixed)
    pairs = [(i, j) for a, i in enumerate(mov) for j in mov[a + 1:]
             if np.isclose(design.w[i], design.w[j]) and np.isclose(design.h[i], design.h[j])
             and not np.isclose(design.power[i], design.power[j])]
    if not pairs:
        return x, y, []
    I, Jp = (np.array(v) for v in zip(*pairs))
    blocks = np.unique(np.concatenate([I, Jp]))
    dp = t(design.power[I] - design.power[Jp])[:, None, None]
    linear = isinstance(thermal, SolverThermal)

    def score(theta):
        return torch.logsumexp(beta * theta.reshape(len(theta), -1), 1) / beta

    log = []
    for _ in range(max_rounds):
        q0 = power_map(design, t(x), t(y), raster)
        U = {int(k): raster(t([x[k]]), t([y[k]]), t([design.w[k]]), t([design.h[k]]), t([1.0])) for k in blocks}
        dU = torch.stack([U[int(j)] - U[int(i)] for i, j in pairs])
        if linear:
            RU = {k: v for k, v in zip(U, thermal.batch(torch.stack(list(U.values()))))}
            th0 = thermal.batch(q0[None])[0]
            th = th0[None] + dp * torch.stack([RU[int(j)] - RU[int(i)] for i, j in pairs])
        else:
            th = thermal.batch(torch.cat([q0[None], q0[None] + dp * dU]))
            th0, th = th[0], th[1:]
        j0, js = float(score(th0[None])[0]), score(th).numpy()
        h0 = hpwl(x, y, design.nets, design.net_weight)
        dh = np.empty(len(pairs))
        for k, (i, j) in enumerate(pairs):
            x[[i, j]], y[[i, j]] = x[[j, i]], y[[j, i]]
            dh[k] = hpwl(x, y, design.nets, design.net_weight) - h0
            x[[i, j]], y[[i, j]] = x[[j, i]], y[[j, i]]
        gain = (j0 - js) - alpha_k_per_m * dh
        b = int(np.argmax(gain))
        if gain[b] <= min_gain_k:
            break
        i, j = pairs[b]
        x[[i, j]], y[[i, j]] = x[[j, i]], y[[j, i]]
        log.append({"swap": (design.names[i], design.names[j]), "dJ_K": float(j0 - js[b]), "dHPWL_m": float(dh[b])})
    return x, y, log


@dataclass
class PlaceResult:
    x: np.ndarray
    y: np.ndarray
    hpwl: float
    overlap_frac: float      # overlap area / total block area
    peak_K: float            # exact solver
    seconds: float
    thermal_seconds: float
    iters: int
    history: list


def place(design: Design, thermal=None, thermal_weight: float = 0.0, *, n: int = 64, iters: int = 1500,
          lr: float = 0.02, beta: float = 2.0, seed: int = 0, exact: SolverThermal | None = None,
          overlap_start: float = 0.05, overlap_end: float = 200.0, log_every: int = 0) -> PlaceResult:
    """Gradient placement of the movable blocks.

    Loss (positions in die fractions, so one lr fits any die size):
        WA wirelength / side  +  w_ov(t) * overlap / mean block area  +  thermal_weight * J / 10 K
    w_ov ramps geometrically from overlap_start to overlap_end (spread, then legalize, as in ePlace).
    """
    side = design.side
    dt = torch.float64
    rng = np.random.default_rng(seed)
    mov = ~design.fixed
    u0 = np.where(mov, 0.5 + 0.02 * rng.standard_normal(design.k), design.x0 / side)
    v0 = np.where(mov, 0.5 + 0.02 * rng.standard_normal(design.k), design.y0 / side)
    u = torch.tensor(u0, dtype=dt, requires_grad=True)
    v = torch.tensor(v0, dtype=dt, requires_grad=True)
    mask = torch.tensor(mov, dtype=dt)
    w, h = torch.tensor(design.w, dtype=dt), torch.tensor(design.h, dtype=dt)
    lo_u, hi_u = torch.tensor(design.w / 2 / side), torch.tensor(1 - design.w / 2 / side)
    lo_v, hi_v = torch.tensor(design.h / 2 / side), torch.tensor(1 - design.h / 2 / side)
    nidx, nmask, nwt = net_tensors(design.nets, design.net_weight)
    area = float((design.w * design.h).mean())
    raster = PowerRaster(side, n)
    opt = torch.optim.Adam([u, v], lr=lr)
    hist, t_th, t0 = [], 0.0, time.perf_counter()
    for it in range(iters):
        frac = it / max(iters - 1, 1)
        w_ov = overlap_start * (overlap_end / overlap_start) ** frac
        gamma = (0.05 - 0.04 * frac) * side            # WA smoothing tightens over time
        x, y = u * side, v * side
        wl = wa_wirelength(x, y, nidx, nmask, nwt, gamma) / side
        ov = pairwise_overlap(x, y, w, h) / area
        loss = wl + w_ov * ov
        J = None
        if thermal is not None and thermal_weight > 0:
            t1 = time.perf_counter()
            J = smooth_peak(thermal(power_map(design, x, y, raster)), beta)
            loss = loss + thermal_weight * J / DT_REF
        opt.zero_grad()
        loss.backward()
        if thermal is not None and thermal_weight > 0:
            t_th += time.perf_counter() - t1
        u.grad *= mask
        v.grad *= mask
        opt.step()
        with torch.no_grad():
            u.copy_(torch.minimum(torch.maximum(u, lo_u), hi_u))
            v.copy_(torch.minimum(torch.maximum(v, lo_v), hi_v))
        if log_every and (it % log_every == 0 or it == iters - 1):
            hist.append({"it": it, "wl": float(wl.detach()), "overlap": float(ov.detach()), "J": None if J is None else float(J.detach())})
    xg, yg = (u * side).detach().numpy(), (v * side).detach().numpy()
    xn, yn = legalize(design, xg, yg)
    secs = time.perf_counter() - t0
    exact = exact or SolverThermal(design.params, n)
    x, y = torch.tensor(xn), torch.tensor(yn)
    with torch.no_grad():
        peak = float(exact(power_map(design, x, y, raster)).max())
        ovf = float(pairwise_overlap(x, y, w, h)) / float((w * h).sum())
    return PlaceResult(xn, yn, hpwl(xn, yn, design.nets, design.net_weight), ovf, peak, secs, t_th, iters, hist)


def gpu_design(side: float = 25e-3, tiles=(6, 6), seed: int = 0, params: dict | None = None) -> Design:
    """A GPU-like block design: compute tiles, L2 slices, a command/front-end block,
    and memory PHYs fixed on the left and right edges.

    Nets: every tile talks to two L2 slices and its neighbours in a ring; every L2
    slice talks to a PHY and the front end. Wirelength alone pulls the hot tiles
    into a tight cluster around the L2, which is exactly where heat piles up.
    """
    rng = np.random.default_rng(seed)
    nt = tiles[0] * tiles[1]
    n_l2, n_phy = 8, 8
    tw = side * 0.8 / tiles[0] * 0.8
    names, w, h, p, fixed, x0, y0 = [], [], [], [], [], [], []

    def add(name, bw, bh, pw, fx=False, cx=0.0, cy=0.0):
        names.append(name), w.append(bw), h.append(bh), p.append(pw), fixed.append(fx), x0.append(cx), y0.append(cy)

    for i in range(nt):                                  # compute tiles, 6 to 14 W each (about 100-200 W/cm^2)
        add(f"sm{i}", tw, tw, float(rng.uniform(6, 14)))
    f = (nt / 36) ** 0.5                                 # uncore scales with the tile count
    for i in range(n_l2):                                # L2 slices: large, cool
        add(f"l2_{i}", tw * 1.6 * f, tw * 0.9 * f, float(rng.uniform(0.8, 1.5)))
    add("frontend", tw * 1.5 * f, tw * 1.5 * f, 6.0)
    phy_h = side / (n_phy // 2)
    for i in range(n_phy):                               # PHYs fixed on the W and E edges
        left = i < n_phy // 2
        j = i % (n_phy // 2)
        add(f"phy{i}", side * 0.05, phy_h * 0.9, 3.0, True,
            side * 0.025 if left else side * 0.975, (j + 0.5) * phy_h)
    l2 = list(range(nt, nt + n_l2))
    fe = nt + n_l2
    phy = list(range(fe + 1, fe + 1 + n_phy))
    nets, wts = [], []
    for i in range(nt):
        a, b = rng.choice(n_l2, 2, replace=False)
        nets.append([i, l2[a], l2[b]]); wts.append(1.0)
        nets.append([i, (i + 1) % nt]); wts.append(0.5)
    for j, s in enumerate(l2):
        nets.append([s, phy[j % n_phy], fe]); wts.append(2.0)
    nets.append([fe] + l2); wts.append(1.0)
    from .package import LARGE_PACKAGE, sample_params, with_die_side
    pr = params or with_die_side(sample_params(np.random.default_rng(seed + 1), LARGE_PACKAGE), side)
    return Design(names, np.array(w), np.array(h), np.array(p), np.array(fixed), np.array(x0), np.array(y0),
                  nets, np.array(wts), side, pr)

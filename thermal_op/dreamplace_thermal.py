"""Thermal term for DREAMPlace global placement.

DREAMPlace minimizes  wirelength + density_weight * density  with Nesterov on
all cell positions (PlaceObj.obj_fn). `enable()` wraps that objective so it
becomes

    wirelength + density_weight * density + lambda_T * J(pos)

where J is the smooth peak die temperature (placement.smooth_peak) of the power
map rasterized from the current positions, computed by either backend
(exact solver or FNO operator). Gradients reach every cell through autograd and
then go through DREAMPlace's own preconditioner like the other terms.

The benchmark coordinates are mapped onto a physical die `side_m` wide, so a
bookshelf design can stand in for an industry-size die (a scaled model: the
netlist structure is real, the physical size and power are chosen).

With `every` > 1 the term is evaluated (with its gradient) every `every`
objective calls and linearized in between, which keeps the CPU cost low.

lambda_T is set when the term switches on (after `start_iter` objective calls,
once cells have spread): lambda_T = ratio * WL / J, so `ratio` is the thermal
term's share of the objective relative to wirelength at that moment. With
follow_density (default) it then grows with DREAMPlace's density weight, which
rises by orders of magnitude during global placement; a fixed lambda_T is soon
negligible next to the density force.

Usage (inside a DREAMPlace checkout, see scripts/dreamplace_thermal.py):

    term = ThermalTerm(placedb, power, side_m=25e-3, backend=..., ratio=0.05)
    enable(term)            # patches PlaceObj.obj_fn
    Placer.place(params, ...)
"""

from __future__ import annotations

import numpy as np
import torch

from .placement import PowerRaster, SolverThermal, smooth_peak


def synthetic_power(placedb, total_w: float, seed: int = 0, block: int = 4000,
                    activity=(0.1, 4.0), macro_rel: float = 0.15) -> np.ndarray:
    """Per-node power [W] for a benchmark without power data.

    Movable cells: power ~ area x activity, with one log-uniform activity per
    contiguous block of `block` node indices (netlists are usually written out
    module by module, so index blocks stand in for modules: a hot module stays a
    connected, hot cluster). Fixed macros get `macro_rel` x the mean cell density
    (SRAM-like). Scaled to `total_w` in all.
    """
    rng = np.random.default_rng(seed)
    nm, nphys = placedb.num_movable_nodes, placedb.num_physical_nodes
    area = placedb.node_size_x[:nphys].astype(np.float64) * placedb.node_size_y[:nphys]
    act = np.exp(rng.uniform(np.log(activity[0]), np.log(activity[1]), size=nm // block + 1))
    p = np.zeros(nphys)
    p[:nm] = area[:nm] * act[np.arange(nm) // block]
    mean_dens = p[:nm].sum() / max(area[:nm].sum(), 1e-30)
    p[nm:] = area[nm:] * mean_dens * macro_rel
    return p * (total_w / p.sum())


def power_from_csv(placedb, path, total_w: float | None = None) -> np.ndarray:
    """Per-node power [W] from a per-instance report (name,...,power_w per line).

    The CSV is what scripts/orfs_power.tcl writes from OpenSTA: one line per
    instance, the instance name first and its total power in watts last; lines
    starting with '#' are comments. Nodes missing from the file get zero power.
    With `total_w`, the powers are scaled so they sum to it (the relative,
    per-gate pattern is kept).
    """
    pw = {}
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.rstrip("\n").split(",")
            pw[parts[0]] = float(parts[-1])
    nphys = placedb.num_physical_nodes
    names = placedb.node_names[:nphys]
    dec = lambda n: n.decode() if isinstance(n, bytes) else str(n)
    p = np.array([pw.get(dec(n), pw.get(dec(n).replace("\\", ""), 0.0)) for n in names], dtype=np.float64)
    if not (p > 0).any():
        raise ValueError(f"no node of the design matched an instance in {path}")
    return p * (total_w / p.sum()) if total_w else p


class ThermalTerm(torch.nn.Module):
    def __init__(self, placedb, power_w: np.ndarray, side_m: float, backend, *, n: int = 64,
                 beta: float = 2.0, ratio: float = 0.05, start_iter: int = 100, every: int = 1,
                 follow_density: bool = True):
        super().__init__()
        self.nphys, self.num_nodes = placedb.num_physical_nodes, placedb.num_nodes
        self.xl, self.yl = float(placedb.xl), float(placedb.yl)
        span = max(placedb.xh - placedb.xl, placedb.yh - placedb.yl)
        self.scale = side_m / float(span)                       # metres per database unit
        t = lambda a: torch.as_tensor(np.asarray(a[: self.nphys], dtype=np.float64))
        self.register_buffer("w", t(placedb.node_size_x) * self.scale)
        self.register_buffer("h", t(placedb.node_size_y) * self.scale)
        self.register_buffer("p", t(power_w))
        self.raster = PowerRaster(side_m, n)
        self.backend, self.beta, self.ratio, self.start_iter = backend, beta, ratio, start_iter
        self.every = max(1, int(every))
        self.follow_density, self.dw0 = follow_density, None
        self.calls, self.lam, self.history = 0, None, []
        self._lin = None                                          # (J0, grad, pos0) between full evaluations

    def linearized(self, pos):
        """J, recomputed with gradient every `every` calls and linearized in between:
        J ~ J0 + g . (pos - pos0). Cuts the raster + backend cost by `every`."""
        if self._lin is None or self.calls % self.every == 0:
            p0 = pos.detach().clone().requires_grad_(True)
            J0 = self(p0)
            (g,) = torch.autograd.grad(J0, p0)
            self._lin = (J0.detach(), g, p0.detach())
        J0, g, p0 = self._lin
        return J0.to(pos) + (g.to(pos) * (pos - p0.to(pos))).sum()

    def peak_map(self, pos: torch.Tensor) -> torch.Tensor:
        """theta (n, n) [K] for a DREAMPlace pos vector (lower-left corners, DB units)."""
        x = pos[: self.nphys].double()
        y = pos[self.num_nodes: self.num_nodes + self.nphys].double()
        xc = (x - self.xl) * self.scale + self.w.to(x) / 2
        yc = (y - self.yl) * self.scale + self.h.to(x) / 2
        q = self.raster(xc, yc, self.w.to(x), self.h.to(x), self.p.to(x))
        return self.backend(q)

    def forward(self, pos):
        return smooth_peak(self.peak_map(pos), self.beta)


_ORIG = {}


def _placeobj_classes():
    """DREAMPlace modules import PlaceObj both as `PlaceObj` and `dreamplace.PlaceObj`
    (its dreamplace/ directory is on sys.path), giving two class objects: patch both."""
    import importlib
    import sys
    out = []
    for name in ("PlaceObj", "dreamplace.PlaceObj"):
        try:
            mod = sys.modules.get(name) or importlib.import_module(name)
        except ImportError:
            continue
        if mod.PlaceObj not in out:
            out.append(mod.PlaceObj)
    return out


def enable(term: ThermalTerm):
    """Patch DREAMPlace's PlaceObj.obj_fn to add the thermal term."""
    for cls in _placeobj_classes():
        _patch(cls, term)
    return term


def _patch(cls, term):
    orig = _ORIG.setdefault(cls, cls.obj_fn)

    def obj_fn(self, pos):
        result = orig(self, pos)
        term.calls += 1
        if term.calls < term.start_iter or term.ratio <= 0:
            return result
        J = (term(pos) if term.every == 1 else term.linearized(pos)).to(result)
        dw = float(self.density_weight.detach().reshape(-1)[0])
        if term.lam is None:
            term.lam = term.ratio * float(self.wirelength.detach()) / max(float(J.detach()), 1e-9)
            term.dw0 = max(dw, 1e-30)
        lam = term.lam * (dw / term.dw0 if term.follow_density else 1.0)
        if term.calls % 20 == 0:
            term.history.append({"call": term.calls, "J_K": float(J.detach()), "lambda": lam,
                                 "wirelength": float(self.wirelength.detach())})
        return result + lam * J

    cls.obj_fn = obj_fn


def disable():
    for cls in list(_ORIG):
        cls.obj_fn = _ORIG.pop(cls)


def exact_peak(placedb, pos: np.ndarray, power_w: np.ndarray, side_m: float, params: dict, n: int = 64,
               refine: bool = False):
    """Peak rise [K] and theta map of a final placement, with the exact solver."""
    term = ThermalTerm(placedb, power_w, side_m, SolverThermal(params, n, refine), n=n)
    with torch.no_grad():
        th = term.peak_map(torch.as_tensor(pos, dtype=torch.float64))
    return float(th.max()), th.numpy()


# --------------------------------------------------------------------------- thermal-driven density
class ThermalInflation:
    """Thermal-driven density: inflate the cells that sit in hot regions, so
    DREAMPlace's own density force makes whitespace exactly there.

    This reuses DREAMPlace's routability-driven cell inflation (RePlAce/DREAMPlace
    `adjust_node_area`): when global placement has spread (overflow below
    params.node_area_adjust_overflow), it asks for a "utilization map", inflates
    each movable cell by  clamp(map ** exponent, min_rate, max_rate)  at its
    location, shrinks the fillers so the total area is unchanged, and restarts the
    density-weight schedule. Up to params.max_num_area_adjust rounds.

    Here the map is temperature instead of routing demand:

        map = theta / percentile(theta, `percentile`)

    so cells in bins hotter than the chosen percentile grow, by up to max_rate,
    and cells elsewhere keep their size. theta comes from either backend, on the
    current (not yet legal) positions.
    """

    def __init__(self, placedb, power_w, side_m, backend, *, n: int = 64, percentile: float = 50.0):
        self.term = ThermalTerm(placedb, power_w, side_m, backend, n=n, ratio=0.0)
        self.placedb, self.n, self.percentile = placedb, n, percentile
        self.span = max(placedb.xh - placedb.xl, placedb.yh - placedb.yl)
        self.rounds, self.cached = [], None

    def thermal_map(self, pos):
        """(n, n) map indexed [x, y] like DREAMPlace's routing maps."""
        import sys
        if sys._getframe(1).f_code.co_name == "evaluate":          # per-iteration metrics: reuse
            m = self.cached if self.cached is not None else torch.ones(self.n, self.n)
            return m.clone().to(pos)
        with torch.no_grad():
            th = self.term.peak_map(pos).float()
        ref = torch.quantile(th.reshape(-1), self.percentile / 100.0).clamp(min=1e-6)
        self.rounds.append({"peak_K": float(th.max()), "ref_K": float(ref)})
        self.cached = (th / ref).T.contiguous()
        return self.cached.clone().to(pos)

    def configure(self, params):
        params.routability_opt_flag = 1
        params.adjust_nctugr_area_flag = 0
        params.adjust_rudy_area_flag = 1
        params.adjust_pin_area_flag = 0
        return params


class _NoPinMap:
    """Pin-utilization stand-in: all ones (no pin-driven inflation, zero reported overflow)."""

    def __call__(self, pos):
        return torch.ones(2, 2, dtype=pos.dtype, device=pos.device)

    def reset(self):
        pass


_ORIG_BUILD = {}


def enable_inflation(infl: ThermalInflation):
    """Patch PlaceObj so the routability inflation machinery runs on temperature."""
    from dreamplace.ops.adjust_node_area import adjust_node_area

    def build_route(self, params, placedb, data_collections):
        return infl.thermal_map

    def build_pin(self, params, placedb, data_collections):
        return _NoPinMap()

    def build_nctugr(self, params, placedb, data_collections):
        return None

    def build_adjust(self, params, placedb, dc):
        nm, nf = placedb.num_movable_nodes, placedb.num_filler_nodes
        mov = (dc.node_size_x[:nm] * dc.node_size_y[:nm]).sum()
        fil = (dc.node_size_x[-nf:] * dc.node_size_y[-nf:]).sum()
        total = (mov + fil) / dc.target_density
        op = adjust_node_area.AdjustNodeArea(
            flat_node2pin_map=dc.flat_node2pin_map, flat_node2pin_start_map=dc.flat_node2pin_start_map,
            pin_weights=dc.pin_weights, xl=placedb.xl, yl=placedb.yl,
            xh=placedb.xl + infl.span, yh=placedb.yl + infl.span,
            num_movable_nodes=nm, num_filler_nodes=nf,
            route_num_bins_x=infl.n, route_num_bins_y=infl.n, pin_num_bins_x=infl.n, pin_num_bins_y=infl.n,
            total_place_area=total, total_whitespace_area=total - mov,
            max_route_opt_adjust_rate=params.max_route_opt_adjust_rate,
            route_opt_adjust_exponent=params.route_opt_adjust_exponent,
            max_pin_opt_adjust_rate=params.max_pin_opt_adjust_rate,
            area_adjust_stop_ratio=params.area_adjust_stop_ratio,
            route_area_adjust_stop_ratio=params.route_area_adjust_stop_ratio,
            pin_area_adjust_stop_ratio=params.pin_area_adjust_stop_ratio,
            unit_pin_capacity=dc.unit_pin_capacity)

        def run(pos, route_map, pin_map):
            return op(pos, dc.node_size_x, dc.node_size_y, dc.pin_offset_x, dc.pin_offset_y,
                      dc.target_density, route_map, None)
        return run

    for cls in _placeobj_classes():
        _ORIG_BUILD.setdefault(cls, {k: getattr(cls, k) for k in (
            "build_route_utilization_map", "build_pin_utilization_map", "build_nctugr_congestion_map",
            "build_adjust_node_area")})
        cls.build_route_utilization_map = build_route
        cls.build_pin_utilization_map = build_pin
        cls.build_nctugr_congestion_map = build_nctugr
        cls.build_adjust_node_area = build_adjust
    return infl


def disable_inflation():
    for cls, orig in list(_ORIG_BUILD.items()):
        for k, f in orig.items():
            setattr(cls, k, f)
        _ORIG_BUILD.pop(cls)

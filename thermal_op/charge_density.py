"""Swap DREAMPlace's density term for a heat term (or a mix of the two).

DREAMPlace's density penalty is the energy of a charge map: every node carries
a charge equal to its area and the kernel is the Poisson Green's function. The
heat penalty 1/2 p^T R p is the same object with two changes, which can be made
one at a time here:

    charge   what a node carries: its area, its power, or a mix
    kernel   Poisson on DREAMPlace's fine grid, or the package's thermal
             response R on an n x n grid (exact solver or trained FNO)

Arms (`ARMS`):
    density      charge = area,  Poisson                 (stock DREAMPlace)
    power        charge = power, Poisson, fine grid      (an ideal heat term: no resolution limit)
    heat         charge = power, kernel R on n x n       (the heat term itself)
    heat-poisson charge = power, Poisson on n x n        (isolates the grid from the kernel)
    mixed        charge = area + g * power, Poisson
    waterfill    charge = area * max(1, s / s_c), Poisson, s = the cell's power density
    density+heat area/Poisson plus mu * (power through R), sharing one weight

Charges are normalized so a cell of average power density has charge = area.
Under uniform power density `power` is then identical to `density`, fillers
included, and target_density plays the same role in both: the cap on charge per
bin. Fillers carry the charge the cells leave free, so in `power` and `heat`
they stand for unused power budget.

Fixed macros block cells only through the density term. With macros="blocked"
they keep a full charge in every arm (cells are told to stay out);
macros="power" gives them just their own power, as a literal heat term would.

The outer loop (weight schedule, gamma schedule, stopping test) sees the overflow
of the charge being spread, i.e. each arm's own constraint. The real area
overflow is measured separately.
"""

from __future__ import annotations

import numpy as np
import torch

from .dreamplace_thermal import _placeobj_classes

ARMS = ("density", "power", "heat", "heat-poisson", "mixed", "waterfill", "density+heat")


def charge_multipliers(arm: str, area: np.ndarray, power: np.ndarray, free: float, whitespace: float = 0.8):
    """Charge / area for every movable cell, and the filler charge multiplier.

    free: filler area (charge left over when every cell carries just its area).
    whitespace: share of `free` that mixed / waterfill hand to the cells.
    """
    s = power / area
    s = s / (power.sum() / area.sum())                          # relative power density, area mean 1
    total = area.sum()
    if arm in ("density", "density+heat"):
        return np.ones_like(s), 1.0
    if arm in ("power", "heat", "heat-poisson"):
        return s, 1.0
    budget = whitespace * free
    if arm == "mixed":
        g = 1.0 + budget / total * s
    elif arm == "waterfill":
        lo, hi = 1e-6, float(s.max())
        for _ in range(100):                                     # sum a (max(1, s/sc) - 1) = budget
            mid = np.sqrt(lo * hi)
            extra = (area * (np.maximum(1.0, s / mid) - 1.0)).sum()
            lo, hi = (mid, hi) if extra > budget else (lo, mid)
        g = np.maximum(1.0, s / hi)
    else:
        raise ValueError(f"unknown arm {arm!r}")
    return g, 1.0 - (area * (g - 1.0)).sum() / max(free, 1e-30)


class _KernelEnergy(torch.autograd.Function):
    """Energy of the op's charge map through a thermal backend; the force uses DREAMPlace's
    own footprint interpolation of the field -grad(theta)."""

    @staticmethod
    def forward(ctx, pos, op, backend, scale):
        ctx.op, ctx.pos = op, pos
        rho = charge_map(op, pos)                                              # [x, y], charge / bin area
        theta = backend(rho.T.double()).T.to(pos).contiguous() * scale         # potential in DREAMPlace units
        t = op.dct2.forward(theta)
        wu, wv = op._wu, op._wv
        ctx.fx = op.idxst_idct.forward(t * wu / 2).contiguous()
        ctx.fy = op.idct_idxst.forward(t * wv / 2).contiguous()
        return (rho * theta).sum().reshape(1)

    @staticmethod
    def backward(ctx, g):
        import dreamplace.ops.electric_potential.electric_potential_cpp as cpp
        o = ctx.op
        if ctx.pos.is_cuda:
            raise NotImplementedError("the heat arms run DREAMPlace's CPU force op")
        out = -cpp.electric_force(
            g, o.num_bins_x, o.num_bins_y, o.num_movable_impacted_bins_x, o.num_movable_impacted_bins_y,
            o.num_filler_impacted_bins_x, o.num_filler_impacted_bins_y, ctx.fx.view([-1]), ctx.fy.view([-1]),
            ctx.pos, o.node_size_x_clamped, o.node_size_y_clamped, o.offset_x, o.offset_y, o.ratio,
            o.bin_center_x, o.bin_center_y, o.xl, o.yl, o.xh, o.yh, o.bin_size_x, o.bin_size_y,
            o.num_movable_nodes, o.num_filler_nodes)
        return out, None, None, None


def charge_map(op, pos, fillers=True):
    """Charge per bin area on the op's grid, indexed [x, y]."""
    from dreamplace.ops.electric_potential.electric_overflow import ElectricDensityMapFunction as F
    if op.initial_density_map is None:
        op.compute_initial_density_map(pos)
    m = F.forward(pos, op.node_size_x_clamped, op.node_size_y_clamped, op.offset_x, op.offset_y, op.ratio,
                  op.bin_center_x, op.bin_center_y, op.initial_density_map, op.target_density,
                  op.xl, op.yl, op.xh, op.yh, op.bin_size_x, op.bin_size_y, op.num_movable_nodes,
                  op.num_filler_nodes if fillers else 0, op.padding, op.padding_mask, op.num_bins_x, op.num_bins_y,
                  op.num_movable_impacted_bins_x, op.num_movable_impacted_bins_y,
                  op.num_filler_impacted_bins_x, op.num_filler_impacted_bins_y,
                  op.deterministic_flag, op.sorted_node_map)
    return m / (op.bin_size_x * op.bin_size_y)


class ChargeField:
    """Builds the ops of one arm; `enable_charge` hooks them into PlaceObj."""

    def __init__(self, placedb, power_w, arm: str, *, backend=None, package: dict | None = None, n: int = 64,
                 whitespace: float = 0.8, mu: float = 1.0, macros: str = "blocked"):
        if arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}")
        if arm in ("heat", "density+heat") and (backend is None or package is None):
            raise ValueError(f"arm {arm!r} needs a thermal backend and its package")
        self.placedb, self.arm, self.backend, self.package, self.n = placedb, arm, backend, package, n
        self.mu, self.macros = mu, macros
        nm, nphys, nn = placedb.num_movable_nodes, placedb.num_physical_nodes, placedb.num_nodes
        area = (np.asarray(placedb.node_size_x, float) * np.asarray(placedb.node_size_y, float))
        self.area, self.total = area, area[:nm].sum()
        free = area[nphys:].sum()
        mean_s = power_w[:nm].sum() / self.total
        g, gf = charge_multipliers(arm, area[:nm], power_w[:nm], free, whitespace)
        self.g = np.ones(nn)
        self.g[:nm], self.g[nphys:] = g, gf
        self.g_power = np.zeros(nn)                              # true power, no fillers
        self.g_power[:nm] = power_w[:nm] / area[:nm] / mean_s
        fixed = area[nm:nphys].sum()
        self.macro_rel = float(power_w[nm:nphys].sum() / fixed / mean_s) if fixed > 0 else 0.0
        if macros == "power" and fixed > 0 and arm in ("power", "heat", "heat-poisson"):
            # macros no longer use up the charge budget: fillers take it over
            td = float(getattr(placedb, "_target_density", 1.0))
            self.g[nphys:] *= 1.0 + fixed * (td - self.macro_rel) / max(free, 1e-30)
        self.charge_total = (area[:nm] * self.g[:nm]).sum()

    # ---- op construction
    def _dress(self, op, g, macros):
        """Give a stock electric op the charges g and this arm's fixed-macro charge."""
        op.ratio = op.ratio * torch.as_tensor(g, dtype=op.ratio.dtype)
        if macros == "power":
            base = op.compute_initial_density_map
            def scaled(pos, *a, **k):
                base(pos, *a, **k)
                op.initial_density_map.mul_(self.macro_rel / op.target_density)
            op.compute_initial_density_map = scaled
        return op

    def _heat_op(self, make, g, macros, backend, scale, fillers=True):
        op = self._dress(make(self.n), g, macros)
        if not fillers:
            op.num_filler_nodes = 0
        M, N = op.num_bins_x, op.num_bins_y
        state = {"ready": False}

        def call(pos):
            if not state["ready"]:
                with torch.no_grad():
                    op(pos)                                       # sets up the DCT plans
                op._wu = torch.arange(M).to(pos).mul(2 * np.pi / M).view(M, 1)
                op._wv = torch.arange(N).to(pos).mul(2 * np.pi / N).view(1, N) * (op.bin_size_x / op.bin_size_y)
                state["ready"] = True
            return _KernelEnergy.apply(pos, op, backend, scale)
        call.op = op
        return call

    def heat_scale(self):
        """theta -> potential such that the die's own 1/(kappa t k^2) equals DREAMPlace's 1/(wu^2 + wv^2)."""
        d = self.package["side"] / self.n
        return self.package["k_die"] * self.package["t_die"] / (4 * d * d)

    def density_op(self, make):
        a = self.arm
        if a in ("density", "power", "mixed", "waterfill"):
            return self._dress(make(None), self.g, self.macros)
        if a == "heat-poisson":
            return self._dress(make(self.n), self.g, self.macros)
        if a == "heat":
            return self._heat_op(make, self.g, self.macros, self.backend, self.heat_scale())
        dens = make(None)
        heat = self._heat_op(make, self.g_power, "power", self.backend, self.heat_scale() * self.mu, fillers=False)
        # DREAMPlace's node force is charge * field in units of its own bin, so rescale to the fine grid
        ratio = heat.op.bin_size_x / dens.bin_size_x
        return lambda pos: dens(pos) + ratio * heat(pos)

    def overflow_op(self, make):
        n = self.n if self.arm in ("heat", "heat-poisson") else None
        op = self._dress(make(n), self.g, self.macros)
        k = self.total / self.charge_total

        def call(pos):
            of, mx = op(pos)
            return of * k, mx
        return call

    def precond_charge(self):
        g = self.g + (self.mu * self.g_power if self.arm == "density+heat" else 0.0)
        return self.area * g


_ORIG = {}


def enable_charge(field: ChargeField):
    def build_pot(self, params, placedb, dc, nx, ny, name, **kw):
        orig = _ORIG[type(self)]["build_electric_potential"]
        if field.arm == "density":                                # stock op: cell inflation needs its reset()
            return orig(self, params, placedb, dc, nx, ny, name, **kw)
        op = field.density_op(lambda n: orig(self, params, placedb, dc, n or nx, n or ny, name, **kw))
        dc.node_areas = torch.as_tensor(field.precond_charge()).to(dc.node_areas)
        return op

    def build_of(self, params, placedb, dc, nx, ny):
        orig = _ORIG[type(self)]["build_electric_overflow"]
        field.area_overflow = orig(self, params, placedb, dc, nx, ny)            # real area, for reporting
        if field.arm == "density":
            return orig(self, params, placedb, dc, nx, ny)
        return field.overflow_op(lambda n: orig(self, params, placedb, dc, n or nx, n or ny))

    for cls in _placeobj_classes():
        _ORIG.setdefault(cls, {k: getattr(cls, k) for k in ("build_electric_potential", "build_electric_overflow")})
        cls.build_electric_potential, cls.build_electric_overflow = build_pot, build_of
    return field


def disable_charge():
    for cls, orig in list(_ORIG.items()):
        for k, f in orig.items():
            setattr(cls, k, f)
        _ORIG.pop(cls)


# --------------------------------------------------------------------------- predictions
def segregated_equilibrium(area, power, die_area: float, arm: str, *, target: float = 1.0, whitespace: float = 1.0,
                           packed: bool = False):
    """What each arm's own optimum looks like if cells of different power density sit in
    different places (hot modules stay together).

    packed=False: charge spread evenly over the whole die (no fillers left, wirelength ignored).
    packed=True:  wirelength pulls the cells together until every occupied bin holds the full
                  charge `target`, and fillers take the rest of the die (what DREAMPlace reaches).

    Returns area density, power density (relative to the die mean) per cell and the area
    overflow sum a max(0, 1 - target / density) / sum a.
    """
    area, power = np.asarray(area, float), np.asarray(power, float)
    util = area.sum() / die_area
    s = power / area / (power.sum() / area.sum())
    g, _ = charge_multipliers(arm, area, power, die_area * target - area.sum(), whitespace)
    level = target if packed or arm in ("mixed", "waterfill") and whitespace == 1.0 else (area * g).sum() / die_area
    rho = level / np.maximum(g, 1e-12)
    of = (area * np.maximum(0.0, 1.0 - target / rho)).sum() / area.sum()
    return rho, rho * s / util, of

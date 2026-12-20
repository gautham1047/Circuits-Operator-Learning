"""Industry-scale die power maps: GPU, server CPU, AI accelerator and random
slicing floorplans, 8 to 32 mm on a side.

At these sizes one 64 x 64 grid cell is 0.1 to 0.5 mm, so a whole CPU core
covers a handful of cells. What sets the temperature is the floorplan (which
block is where) and the workload (how hard each block is running), so the
generator is built around those two things:

* an archetype lays out typed rectangles (logic, hot logic, SRAM, IO/PHY,
  uncore) in die-fraction coordinates;
* a workload scales the activity of every compute tile (all on, partly idle,
  a hot cluster, random throttling);
* relative densities are turned into W/m^2 by drawing a die-average density
  and capping the hottest block.

Intra-block texture is a smooth lognormal field, or, when real placed designs
are given (`blocks`, from real_maps.load_blocks), the resized power pattern of
a real block for logic tiles.

Rectangles are drawn on an oversampled grid and block-averaged, so edges that
fall inside a cell give fractional coverage instead of jumping by a cell.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .constants import W_PER_CM2

ARCHETYPES = ("gpu", "cpu", "accel", "slicing")
WORKLOADS = ("full", "partial", "cluster", "random")

# relative power density by block type (logic = 1), log-uniform ranges
REL_DENSITY = {
    "logic": (1.0, 1.0),
    "hot": (2.0, 5.0),        # ALUs / FPUs / tensor cores inside a tile
    "sram": (0.08, 0.35),     # caches, register files at low activity
    "io": (0.2, 0.7),         # SerDes / memory PHYs
    "uncore": (0.15, 0.5),    # NoC, control, misc glue
}


@dataclass
class SocConfig:
    resolution: int = 64
    oversample: int = 4
    archetype: str = "random"                 # gpu | cpu | accel | slicing | random
    archetype_p: tuple = (0.35, 0.3, 0.15, 0.2)
    workload_p: tuple = (0.35, 0.25, 0.2, 0.2)
    avg_w_cm2: tuple = (20.0, 150.0)          # die-average density, log-uniform
    max_w_cm2: float = 500.0                  # cap on the hottest cell
    leakage_frac: tuple = (0.02, 0.1)         # floor everywhere, as a fraction of logic density
    texture_sigma: tuple = (0.05, 0.3)        # lognormal intra-block variation
    real_block_p: float = 0.5                 # chance a logic tile uses a real block pattern (if given)

    def to_dict(self) -> dict:
        return asdict(self)


def _lu(rng, lo_hi):
    lo, hi = lo_hi
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


class _Canvas:
    """Typed rectangles painted in die-fraction coordinates on an m x m grid."""

    def __init__(self, m: int):
        self.m = m
        self.rel = np.zeros((m, m))
        self.blocks: list[dict] = []

    def _slice(self, x0, y0, w, h):
        m = self.m
        i0, i1 = int(round(x0 * m)), int(round((x0 + w) * m))
        j0, j1 = int(round(y0 * m)), int(round((y0 + h) * m))
        i1, j1 = max(i1, i0 + 1), max(j1, j0 + 1)
        return slice(max(j0, 0), min(j1, m)), slice(max(i0, 0), min(i1, m))

    def paint(self, x0, y0, w, h, rel, kind, pattern=None, **info):
        sl = self._slice(x0, y0, w, h)
        if pattern is None:
            self.rel[sl] = rel
        else:
            self.rel[sl] = rel * _resize(pattern, self.rel[sl].shape)
        self.blocks.append({"kind": kind, "rect": [float(x0), float(y0), float(w), float(h)],
                            "rel": float(rel), **info})


def _resize(pattern: np.ndarray, shape) -> np.ndarray:
    """Nearest-neighbour resize of a (normalized, mean 1) pattern to `shape`."""
    ph, pw = pattern.shape
    jj = np.minimum((np.arange(shape[0]) + 0.5) * ph / shape[0], ph - 1).astype(int)
    ii = np.minimum((np.arange(shape[1]) + 0.5) * pw / shape[1], pw - 1).astype(int)
    out = pattern[np.ix_(jj, ii)]
    return out / max(out.mean(), 1e-12)


def _smooth_field(rng, m: int, sigma: float, corr: float = 0.08) -> np.ndarray:
    """Mean-1 lognormal field with correlation length ~corr (die fraction)."""
    k = np.fft.fftfreq(m)
    kx, ky = np.meshgrid(k, k)
    s = corr * m                                           # Gaussian kernel std in grid cells
    spec = np.exp(-0.5 * (2 * np.pi * s) ** 2 * (kx ** 2 + ky ** 2))
    g = np.real(np.fft.ifft2(np.fft.fft2(rng.normal(size=(m, m))) * spec))
    g = (g - g.mean()) / max(g.std(), 1e-12)
    f = np.exp(sigma * g)
    return f / f.mean()


# --------------------------------------------------------------------------- workloads
def _activity(rng, centers: np.ndarray, workload: str, meta: dict) -> np.ndarray:
    """Activity in (0, 1] per compute tile, from tile centres (k, 2) in die fractions."""
    k = len(centers)
    if workload == "full":
        a = rng.uniform(0.85, 1.0, size=k)
    elif workload == "partial":
        frac_idle = rng.uniform(0.2, 0.7)
        a = np.where(rng.random(k) < frac_idle, rng.uniform(0.03, 0.15, size=k), rng.uniform(0.8, 1.0, size=k))
        meta["idle_frac"] = frac_idle
    elif workload == "cluster":
        c = rng.uniform(0.15, 0.85, size=2)
        r = rng.uniform(0.15, 0.45)
        d2 = ((centers - c) ** 2).sum(1)
        a = 0.05 + 0.95 * np.exp(-0.5 * d2 / r ** 2)
        meta["cluster"] = {"center": c.tolist(), "radius": r}
    else:  # random throttling
        a = rng.uniform(0.1, 1.0, size=k)
    return a


# --------------------------------------------------------------------------- archetypes
def _tile(cv: _Canvas, rng, x0, y0, w, h, act, dens, cfg, patterns, sram_frac=(0.2, 0.45)):
    """A compute tile: logic with a hot sub-block and an SRAM slice."""
    use_real = patterns and rng.random() < cfg.real_block_p
    pat = patterns[int(rng.integers(len(patterns)))] if use_real else None
    sf = rng.uniform(*sram_frac)
    horiz = rng.random() < 0.5
    if horiz:      # SRAM strip along the top or bottom
        sh = h * sf
        sy = y0 if rng.random() < 0.5 else y0 + h - sh
        ly = y0 + sh if sy == y0 else y0
        cv.paint(x0, sy, w, sh, dens["sram"] * (0.3 + 0.7 * act), "sram")
        lx, lw, lh = x0, w, h - sh
    else:
        sw = w * sf
        sx = x0 if rng.random() < 0.5 else x0 + w - sw
        lx = x0 + sw if sx == x0 else x0
        cv.paint(sx, y0, sw, h, dens["sram"] * (0.3 + 0.7 * act), "sram")
        ly, lw, lh = y0, w - sw, h
    cv.paint(lx, ly, lw, lh, act, "logic", pattern=pat, real=bool(use_real))
    if pat is None:  # synthetic hot sub-block (FPU / tensor core)
        hw, hh = lw * rng.uniform(0.25, 0.6), lh * rng.uniform(0.25, 0.6)
        hx, hy = lx + rng.uniform(0, lw - hw), ly + rng.uniform(0, lh - hh)
        cv.paint(hx, hy, hw, hh, act * dens["hot"], "hot")


def _edge_ring(cv: _Canvas, rng, dens, sides, width):
    """IO / PHY strips along the chosen die edges. Returns the inner box."""
    x0, y0, x1, y1 = 0.0, 0.0, 1.0, 1.0
    for s in sides:
        if s == "W":
            cv.paint(0, 0, width, 1, dens["io"], "io"); x0 = width
        elif s == "E":
            cv.paint(1 - width, 0, width, 1, dens["io"], "io"); x1 = 1 - width
        elif s == "S":
            cv.paint(0, 0, 1, width, dens["io"], "io"); y0 = width
        elif s == "N":
            cv.paint(0, 1 - width, 1, width, dens["io"], "io"); y1 = 1 - width
    return x0, y0, x1, y1


def _grid_tiles(cv, rng, box, nx, ny, gap, workload, dens, cfg, patterns, meta, sram_frac=(0.2, 0.45)):
    x0, y0, x1, y1 = box
    tw, th = (x1 - x0) / nx, (y1 - y0) / ny
    centers = np.array([[x0 + (i + 0.5) * tw, y0 + (j + 0.5) * th] for j in range(ny) for i in range(nx)])
    act = _activity(rng, centers, workload, meta)
    cv.paint(x0, y0, x1 - x0, y1 - y0, dens["uncore"], "uncore")   # NoC between tiles
    for (cx, cy), a in zip(centers, act):
        _tile(cv, rng, cx - tw / 2 + gap * tw / 2, cy - th / 2 + gap * th / 2,
              tw * (1 - gap), th * (1 - gap), float(a), dens, cfg, patterns, sram_frac)
    return act


def _gpu(cv, rng, dens, cfg, patterns, workload, meta):
    sides = ["W", "E"] if rng.random() < 0.5 else ["W", "E", "N", "S"]
    box = _edge_ring(cv, rng, dens, sides, rng.uniform(0.04, 0.09))
    x0, y0, x1, y1 = box
    l2 = rng.uniform(0.08, 0.2) * (y1 - y0)                       # central L2 band
    ym = y0 + (y1 - y0 - l2) / 2
    cv.paint(x0, ym, x1 - x0, l2, dens["sram"], "sram", role="L2")
    nx = int(rng.integers(4, 13))
    ny = int(rng.integers(2, 7))
    meta.update(tiles=[nx, 2 * ny], io_sides=sides)
    a1 = _grid_tiles(cv, rng, (x0, y0, x1, ym), nx, ny, rng.uniform(0.05, 0.2), workload, dens, cfg, patterns, meta)
    a2 = _grid_tiles(cv, rng, (x0, ym + l2, x1, y1), nx, ny, rng.uniform(0.05, 0.2), workload, dens, cfg, patterns, meta)
    return np.concatenate([a1, a2])


def _cpu(cv, rng, dens, cfg, patterns, workload, meta):
    sides = list(rng.choice(["W", "E", "N", "S"], size=int(rng.integers(1, 3)), replace=False))
    box = _edge_ring(cv, rng, dens, sides, rng.uniform(0.05, 0.12))
    x0, y0, x1, y1 = box
    n_side = int(rng.integers(2, 9))                              # 4 .. 64 cores
    nx, ny = n_side, int(max(1, n_side + rng.integers(-1, 2)))
    meta.update(cores=[nx, ny], io_sides=sides)
    # LLC slices: each core tile gets a big SRAM share (private L2 + LLC slice)
    return _grid_tiles(cv, rng, box, nx, ny, rng.uniform(0.04, 0.12), workload, dens, cfg, patterns, meta,
                       sram_frac=(0.35, 0.6))


def _accel(cv, rng, dens, cfg, patterns, workload, meta):
    sides = ["W", "E"] if rng.random() < 0.6 else ["N", "S"]
    box = _edge_ring(cv, rng, dens, sides, rng.uniform(0.05, 0.1))
    x0, y0, x1, y1 = box
    cv.paint(x0, y0, x1 - x0, y1 - y0, dens["sram"], "sram", role="buffers")
    na = int(rng.integers(1, 5))
    cols = 1 if na == 1 else 2
    rows = int(np.ceil(na / cols))
    w, h = (x1 - x0) / cols, (y1 - y0) / rows
    centers, rects = [], []
    for i in range(na):
        cx, cy = x0 + (i % cols + 0.5) * w, y0 + (i // cols + 0.5) * h
        fw, fh = rng.uniform(0.5, 0.75), rng.uniform(0.5, 0.75)
        rects.append((cx - fw * w / 2, cy - fh * h / 2, fw * w, fh * h))
        centers.append((cx, cy))
    act = _activity(rng, np.array(centers), workload, meta)
    for (rx, ry, rw, rh), a in zip(rects, act):
        cv.paint(rx, ry, rw, rh, float(a) * dens["hot"] ** 0.5, "hot", role="array")   # dense MAC array
        cv.paint(rx + rw, ry, min(0.08 * rw, x1 - rx - rw), rh, float(a), "logic", role="vector")
    meta.update(arrays=na, io_sides=sides)
    return act


def _slicing(cv, rng, dens, cfg, patterns, workload, meta):
    """Random guillotine floorplan, 8 to 60 typed blocks."""
    target = int(rng.integers(8, 61))
    rects = [(0.0, 0.0, 1.0, 1.0)]
    while len(rects) < target:
        i = int(np.argmax([w * h for _, _, w, h in rects]))
        x, y, w, h = rects.pop(i)
        f = rng.uniform(0.3, 0.7)
        if (w >= h) if rng.random() < 0.8 else (w < h):
            rects += [(x, y, w * f, h), (x + w * f, y, w * (1 - f), h)]
        else:
            rects += [(x, y, w, h * f), (x, y + h * f, w, h * (1 - f))]
    kinds = rng.choice(["compute", "sram", "io", "uncore"], size=len(rects), p=[0.45, 0.3, 0.1, 0.15])
    comp = [r for r, k in zip(rects, kinds) if k == "compute"]
    centers = np.array([[x + w / 2, y + h / 2] for x, y, w, h in comp]) if comp else np.zeros((0, 2))
    act = _activity(rng, centers, workload, meta) if comp else np.zeros(0)
    ai = 0
    for (x, y, w, h), k in zip(rects, kinds):
        if k == "compute":
            _tile(cv, rng, x, y, w, h, float(act[ai]), dens, cfg, patterns); ai += 1
        else:
            cv.paint(x, y, w, h, dens[k], str(k))
    meta.update(n_blocks=len(rects))
    return act


_BUILDERS = {"gpu": _gpu, "cpu": _cpu, "accel": _accel, "slicing": _slicing}


# --------------------------------------------------------------------------- top level
def block_patterns(blocks, n: int = 32) -> list[np.ndarray]:
    """Mean-1 power patterns of real placed designs, for logic-tile texture."""
    from .real_maps import block_map
    out = []
    for b in blocks:
        q, _ = block_map(b, n)
        if q.sum() > 0:
            out.append(q / q.mean())
    return out


def sample_soc(rng: np.random.Generator, side_m: float, cfg: SocConfig | None = None,
               meta: dict | None = None, patterns: list | None = None) -> np.ndarray:
    """One industry-scale die power map, (N, N) in W/m^2, for a die `side_m` on a side."""
    cfg = cfg or SocConfig()
    meta = {} if meta is None else meta
    n, m = cfg.resolution, cfg.resolution * cfg.oversample
    arch = cfg.archetype if cfg.archetype != "random" else str(rng.choice(ARCHETYPES, p=cfg.archetype_p))
    workload = str(rng.choice(WORKLOADS, p=cfg.workload_p))
    dens = {k: _lu(rng, v) for k, v in REL_DENSITY.items()}
    cv = _Canvas(m)
    act = _BUILDERS[arch](cv, rng, dens, cfg, patterns, workload, meta)

    rel = cv.rel * _smooth_field(rng, m, rng.uniform(*cfg.texture_sigma), corr=rng.uniform(0.02, 0.1))
    rel += _lu(rng, cfg.leakage_frac)                      # leakage floor
    rel = rel.reshape(n, cfg.oversample, n, cfg.oversample).mean(axis=(1, 3))

    avg = _lu(rng, cfg.avg_w_cm2)
    q = rel * (avg / rel.mean())
    if q.max() > cfg.max_w_cm2:                            # cap the hottest cell, keep the pattern
        q *= cfg.max_w_cm2 / q.max()
    meta.update(source="soc", archetype=arch, workload=workload, side_mm=side_m * 1e3,
                rel_density={k: float(v) for k, v in dens.items()},
                mean_activity=float(np.mean(act)) if len(act) else 0.0,
                avg_w_cm2=float(q.mean()), max_w_cm2=float(q.max()),
                total_power_W=float(q.mean() * W_PER_CM2 * side_m ** 2),
                n_blocks_painted=len(cv.blocks))
    return q * W_PER_CM2

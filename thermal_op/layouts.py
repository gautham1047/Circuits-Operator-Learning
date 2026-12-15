"""Random die generators: power maps, material maps, heat-sink maps and die shapes.

Power-map families
------------------
* "floorplan": rectangular macros (cores, caches, accelerators) of different
  power densities on a leakage background, i.e. a block-level floorplan.
* "cells":     a standard-cell placement. Thousands of cells are drawn from a
  mixture of Gaussian clusters plus a uniform spread, each with a lognormal
  power, and splatted onto the grid with bilinear (cloud-in-cell) weights, the
  same differentiable density trick analytical placers (ePlace/DREAMPlace) use.
  This is the input a thermal-aware placer will feed the operator.
* "mixed":     macros plus cell clusters.
* "random":    pick one of the above per sample.

Every rectangle is snapped to the grid, so interfaces line up with cell edges
and with the FEM mesh.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .constants import MATERIALS, K_SILICON, W_PER_CM2
from .representation import ThermalProblem

FAMILIES = ("floorplan", "cells", "mixed")


@dataclass
class GeneratorConfig:
    resolution: int = 64
    family: str = "random"                    # floorplan | cells | mixed | random

    # die geometry
    side_mm: tuple = (1.0, 5.0)               # log-uniform
    thickness_um: tuple = (100.0, 775.0)      # uniform
    T_amb: float = 25.0
    notch_prob: float = 0.0                   # chance of a non-rectangular die (cut-outs)

    # power
    background_w_cm2: tuple = (1.0, 10.0)     # leakage floor, log-uniform
    macro_count: tuple = (2, 8)
    macro_size_frac: tuple = (0.08, 0.40)     # macro side / die side
    macro_w_cm2: tuple = (10.0, 150.0)        # log-uniform
    cell_count: tuple = (500, 20000)          # log-uniform
    cell_clusters: tuple = (1, 6)
    cell_cluster_sigma: tuple = (0.02, 0.15)  # fraction of die side
    cell_uniform_frac: tuple = (0.05, 0.4)
    cell_region_w_cm2: tuple = (10.0, 80.0)   # average density the cells add, log-uniform

    # materials
    inclusion_count: tuple = (0, 0)               # monolithic die: uniform Si by default; raise for packages/stacks
    inclusion_materials: tuple = ("copper_tsv_array", "beol_dense", "polysilicon")
    inclusion_size_frac: tuple = (0.05, 0.35)
    trench_prob: float = 0.0                  # chance of thin low-k oxide slots (off by default)
    trench_count: tuple = (1, 3)

    # cooling
    h_w_m2k: tuple = (1e4, 1e5)               # log-uniform mean coupling to sink
    h_ramp_prob: float = 0.5                  # linear gradient (e.g. coolant inlet -> outlet)
    h_ramp_min: tuple = (0.4, 0.9)            # weakest end as a fraction of the strongest
    h_void_prob: float = 0.2                  # poor-TIM patch
    h_void_factor: tuple = (0.05, 0.3)

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- helpers
def _loguniform(rng, lo, hi):
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def _randint(rng, lo_hi):
    return int(rng.integers(lo_hi[0], lo_hi[1] + 1))


def _rect(rng, n, frac_range):
    """Random grid-aligned rectangle (x0, y0, w, h) in cell units."""
    w = max(1, int(round(rng.uniform(*frac_range) * n)))
    h = max(1, int(round(rng.uniform(*frac_range) * n)))
    x0 = int(rng.integers(0, n - w + 1))
    y0 = int(rng.integers(0, n - h + 1))
    return x0, y0, w, h


def splat_bilinear(x: np.ndarray, y: np.ndarray, w: np.ndarray, n: int) -> np.ndarray:
    """Cloud-in-cell deposit of weights w at unit-square points (x, y) onto an
    (n, n) cell-centred grid. Total weight is conserved."""
    gx = np.clip(x * n - 0.5, 0.0, n - 1.0)
    gy = np.clip(y * n - 0.5, 0.0, n - 1.0)
    i0 = np.minimum(gx.astype(int), n - 2) if n > 1 else np.zeros_like(gx, dtype=int)
    j0 = np.minimum(gy.astype(int), n - 2) if n > 1 else np.zeros_like(gy, dtype=int)
    fx, fy = gx - i0, gy - j0
    out = np.zeros(n * n)
    for di, dj, wt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
                       (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        np.add.at(out, (j0 + dj) * n + (i0 + di), w * wt)
    return out.reshape(n, n)


# --------------------------------------------------------------------------- pieces
def sample_mask(rng, cfg: GeneratorConfig, meta: dict) -> np.ndarray:
    n = cfg.resolution
    mask = np.ones((n, n), dtype=bool)
    if rng.random() < cfg.notch_prob:
        cuts = []
        for _ in range(_randint(rng, (1, 2))):
            w = int(rng.uniform(0.15, 0.45) * n)
            h = int(rng.uniform(0.15, 0.45) * n)
            corner = int(rng.integers(4))
            x0 = 0 if corner in (0, 2) else n - w
            y0 = 0 if corner in (0, 1) else n - h
            mask[y0:y0 + h, x0:x0 + w] = False
            cuts.append((x0, y0, w, h))
        meta["cutouts"] = cuts
    return mask


def sample_conductivity(rng, cfg: GeneratorConfig, meta: dict) -> np.ndarray:
    n = cfg.resolution
    k = np.full((n, n), K_SILICON)
    incl = []
    for _ in range(_randint(rng, cfg.inclusion_count)):
        name = str(rng.choice(cfg.inclusion_materials))
        x0, y0, w, h = _rect(rng, n, cfg.inclusion_size_frac)
        k[y0:y0 + h, x0:x0 + w] = MATERIALS[name]
        incl.append({"material": name, "rect": (x0, y0, w, h)})
    if rng.random() < cfg.trench_prob:
        for _ in range(_randint(rng, cfg.trench_count)):
            width = int(rng.integers(1, max(2, n // 32) + 1))
            length = int(rng.uniform(0.3, 0.9) * n)
            pos = int(rng.integers(0, n - width + 1))
            start = int(rng.integers(0, n - length + 1))
            if rng.random() < 0.5:   # vertical slot
                rect = (pos, start, width, length)
            else:                    # horizontal slot
                rect = (start, pos, length, width)
            x0, y0, w, h = rect
            k[y0:y0 + h, x0:x0 + w] = MATERIALS["oxide_trench"]
            incl.append({"material": "oxide_trench", "rect": rect})
    meta["inclusions"] = incl
    return k


def sample_heatsink(rng, cfg: GeneratorConfig, meta: dict) -> np.ndarray:
    n = cfg.resolution
    h0 = _loguniform(rng, *cfg.h_w_m2k)
    h = np.full((n, n), h0)
    hm = {"h_mean": h0}
    if rng.random() < cfg.h_ramp_prob:
        lo = rng.uniform(*cfg.h_ramp_min)
        ang = rng.uniform(0, 2 * np.pi)
        c = (np.arange(n) + 0.5) / n
        X, Y = np.meshgrid(c, c, indexing="xy")
        s = (X - 0.5) * np.cos(ang) + (Y - 0.5) * np.sin(ang)
        s = (s - s.min()) / max(np.ptp(s), 1e-12)
        h *= lo + (1 - lo) * s
        hm["ramp"] = {"min_factor": lo, "angle": ang}
    if rng.random() < cfg.h_void_prob:
        x0, y0, w, hh = _rect(rng, n, (0.05, 0.25))
        f = rng.uniform(*cfg.h_void_factor)
        h[y0:y0 + hh, x0:x0 + w] *= f
        hm["void"] = {"rect": (x0, y0, w, hh), "factor": f}
    meta["heatsink"] = hm
    return h


def _macros(rng, cfg, n, meta):
    q = np.zeros((n, n))
    blocks = []
    for _ in range(_randint(rng, cfg.macro_count)):
        x0, y0, w, h = _rect(rng, n, cfg.macro_size_frac)
        dens = _loguniform(rng, *cfg.macro_w_cm2)
        q[y0:y0 + h, x0:x0 + w] = dens * W_PER_CM2      # later macros overwrite earlier ones
        blocks.append({"rect": (x0, y0, w, h), "w_cm2": dens})
    meta["macros"] = blocks
    return q


def _cells(rng, cfg, n, meta, avoid=None):
    n_cells = int(_loguniform(rng, *cfg.cell_count))
    n_clu = _randint(rng, cfg.cell_clusters)
    uni = rng.uniform(*cfg.cell_uniform_frac)
    n_uni = int(uni * n_cells)
    n_clustered = n_cells - n_uni
    centers = rng.uniform(0.1, 0.9, size=(n_clu, 2))
    sigmas = rng.uniform(*cfg.cell_cluster_sigma, size=n_clu)
    weights = rng.dirichlet(np.ones(n_clu))
    which = rng.choice(n_clu, size=n_clustered, p=weights)
    pts = centers[which] + rng.normal(size=(n_clustered, 2)) * sigmas[which, None]
    pts = np.vstack([pts, rng.uniform(0, 1, size=(n_uni, 2))])
    pts = np.clip(pts, 0.0, 1.0 - 1e-9)
    # lognormal per-cell power, normalized so the cells add `region` W/cm^2 over the die
    p = rng.lognormal(mean=0.0, sigma=0.8, size=len(pts))
    region = _loguniform(rng, *cfg.cell_region_w_cm2)
    density = splat_bilinear(pts[:, 0], pts[:, 1], p, n)
    density *= region * W_PER_CM2 * n * n / density.sum()   # mean over grid == region
    meta["cells"] = {"count": n_cells, "clusters": centers.tolist(), "sigmas": sigmas.tolist(),
                     "uniform_frac": uni, "w_cm2_avg": region}
    return density


def sample_power(rng, cfg: GeneratorConfig, family: str, meta: dict) -> np.ndarray:
    n = cfg.resolution
    bg = _loguniform(rng, *cfg.background_w_cm2)
    meta["background_w_cm2"] = bg
    q = np.full((n, n), bg * W_PER_CM2)
    if family in ("floorplan", "mixed"):
        mac = _macros(rng, cfg, n, meta)
        q = np.maximum(q, mac)
    if family in ("cells", "mixed"):
        q = q + _cells(rng, cfg, n, meta)
    return q


# --------------------------------------------------------------------------- top level
def generate_problem(rng: np.random.Generator, cfg: GeneratorConfig) -> ThermalProblem:
    family = cfg.family if cfg.family != "random" else str(rng.choice(FAMILIES))
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}")
    meta: dict = {"family": family}
    side = _loguniform(rng, *cfg.side_mm) * 1e-3
    thickness = rng.uniform(*cfg.thickness_um) * 1e-6
    mask = sample_mask(rng, cfg, meta)
    k = sample_conductivity(rng, cfg, meta)
    h = sample_heatsink(rng, cfg, meta)
    q = sample_power(rng, cfg, family, meta)
    q = np.where(mask, q, 0.0)
    return ThermalProblem(side=side, thickness=thickness, q=q, k=k, h=h, mask=mask,
                          T_amb=cfg.T_amb, meta=meta)

"""Power maps from real placed designs (OpenROAD-flow-scripts).

`openroad/dump_power.tcl` writes, per placed design, a directory with

    instances.csv   name, master, x_um, y_um, w_um, h_um, internal_w, switching_w, leakage_w, total_w
    design.json     die_um / core_um boxes [x0, y0, x1, y1], total_power_w, input_activity

This module loads those as `Block`s and builds die power maps from them:

* `block_map`      one design on its own die, power density on an N x N grid.
* `compose_die`    several blocks (copies allowed, rotated / mirrored) placed at
                   their TRUE physical size on a larger die, plus a leakage floor.
                   This is how a real SoC looks: many blocks, each with real
                   cell-level structure, at a scale where the package matters.

Power densities are the real ones from OpenSTA (vectorless activity), optionally
rescaled per block by `power_scale` to model other activity factors or clocks.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .layouts import splat_bilinear


@dataclass
class Block:
    name: str
    x: np.ndarray           # cell centres relative to die origin [m]
    y: np.ndarray
    power: np.ndarray       # total power per cell [W]
    width: float            # die width [m]
    height: float           # die height [m]
    meta: dict

    @property
    def total_power(self) -> float:
        return float(self.power.sum())

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def mean_density_w_cm2(self) -> float:
        return self.total_power / self.area / 1e4


def _spread_macros(x, y, w, h, p, pitch):
    """Instances larger than `pitch` (SRAM macros) dissipate over their whole
    footprint: replace each by a k x l lattice of points sharing its power."""
    big = (w > pitch) | (h > pitch)
    xs, ys, ps = [x[~big]], [y[~big]], [p[~big]]
    for i in np.flatnonzero(big):
        k = int(min(64, np.ceil(w[i] / pitch)))
        l = int(min(64, np.ceil(h[i] / pitch)))
        gx = x[i] + ((np.arange(k) + 0.5) / k - 0.5) * w[i]
        gy = y[i] + ((np.arange(l) + 0.5) / l - 0.5) * h[i]
        X, Y = np.meshgrid(gx, gy)
        xs.append(X.ravel()), ys.append(Y.ravel()), ps.append(np.full(k * l, p[i] / (k * l)))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ps), int(big.sum())


def load_block(directory, macro_pitch_um: float = 5.0) -> Block:
    d = Path(directory)
    info = json.loads((d / "design.json").read_text())
    x0, y0, x1, y1 = info["die_um"]
    cols = {k: [] for k in ("x", "y", "w", "h", "p")}
    with open(d / "instances.csv", newline="") as f:
        for row in csv.DictReader(f):
            cols["x"].append(float(row["x_um"])), cols["y"].append(float(row["y_um"]))
            cols["w"].append(float(row["w_um"])), cols["h"].append(float(row["h_um"]))
            cols["p"].append(float(row.get("spread_w") or row["total_w"]))
    x, y, w, h, p = (np.array(cols[k]) for k in ("x", "y", "w", "h", "p"))
    x, y, p, n_macro = _spread_macros(x - x0, y - y0, w, h, p, macro_pitch_um)
    um = 1e-6
    return Block(name=d.name, x=x * um, y=y * um, power=p, width=(x1 - x0) * um, height=(y1 - y0) * um,
                 meta={**info, "n_instances": len(w), "n_macros": n_macro})


def load_blocks(root) -> list[Block]:
    return [load_block(p) for p in sorted(Path(root).iterdir()) if (p / "design.json").exists()]


def _raster(x, y, p, side, n, oversample=4):
    """Power [W] at points (x, y) in [0, side)^2 -> density [W/m^2] on n x n.
    Bilinear splat on an oversampled grid, then block-averaged (DREAMPlace-style
    density, smooth to the sub-cell position)."""
    m = n * oversample
    u = np.clip(x / side, 0, 1 - 1e-12)
    v = np.clip(y / side, 0, 1 - 1e-12)
    fine = splat_bilinear(u, v, p, m)                    # total power per fine bin (sums to p.sum())
    coarse = fine.reshape(n, oversample, n, oversample).sum(axis=(1, 3))
    return coarse / (side / n) ** 2


def block_map(block: Block, n: int = 64) -> tuple[np.ndarray, float]:
    """One design on its own (square-padded) die. Returns (q [W/m^2], side [m])."""
    side = max(block.width, block.height)
    return _raster(block.x, block.y, block.power, side, n), side


def _orient(block: Block, k: int, flip: bool):
    """Cell coords after k quarter turns and an optional mirror; returns x, y, w, h."""
    x, y, w, h = block.x.copy(), block.y.copy(), block.width, block.height
    if flip:
        x = w - x
    for _ in range(k % 4):
        x, y, w, h = h - y, x, h, w
    return x, y, w, h


@dataclass
class ComposeConfig:
    resolution: int = 64
    n_instances: tuple = (2, 24)            # block copies on the die (uniform int)
    utilization: tuple = (0.25, 0.7)        # placed block area / die area
    power_scale: tuple = (0.3, 3.0)         # per-instance activity / clock rescale, log-uniform
    leakage_w_cm2: tuple = (0.5, 5.0)       # floor everywhere (caches, glue logic), log-uniform
    max_tries: int = 200


def compose_die(rng: np.random.Generator, blocks: list[Block], cfg: ComposeConfig | None = None):
    """Random multi-block die at true scale. Returns (q [W/m^2] (N, N), side [m], meta)."""
    cfg = cfg or ComposeConfig()
    k = int(rng.integers(cfg.n_instances[0], cfg.n_instances[1] + 1))
    picks = [blocks[i] for i in rng.integers(0, len(blocks), size=k)]
    util = rng.uniform(*cfg.utilization)
    side = float(np.sqrt(sum(b.area for b in picks) / util))
    side = max(side, 1.05 * max(max(b.width, b.height) for b in picks))

    placed, names, xs, ys, ps = [], [], [], [], []
    for b in sorted(picks, key=lambda b: -b.area):      # big first packs better
        x, y, w, h = _orient(b, int(rng.integers(4)), bool(rng.integers(2)))
        for _ in range(cfg.max_tries):
            ox, oy = rng.uniform(0, side - w), rng.uniform(0, side - h)
            if all(ox + w <= a or a + aw <= ox or oy + h <= c or c + ch <= oy for a, c, aw, ch in placed):
                break
        else:
            continue                                     # no room: drop this copy
        s = float(np.exp(rng.uniform(*np.log(cfg.power_scale))))
        placed.append((ox, oy, w, h)), names.append(b.name)
        xs.append(x + ox), ys.append(y + oy), ps.append(b.power * s)
    n = cfg.resolution
    q = _raster(np.concatenate(xs), np.concatenate(ys), np.concatenate(ps), side, n)
    leak = float(np.exp(rng.uniform(*np.log(cfg.leakage_w_cm2))))
    q += leak * 1e4
    meta = {"source": "real", "side_m": side, "utilization": util, "leakage_w_cm2": leak,
            "blocks": names,
            "rects_m": [list(map(float, r)) for r in placed]}
    return q, side, meta

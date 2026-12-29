"""Multi-layer package problems: what the network sees and how data is made.

This replaces the single-sheet (h-map) representation for training data. The
single sheet was off by up to 13 K against HotSpot on EV6 even with the
best-fit h, because heat spreading in the TIM, spreader and sink is not a
local coupling. Here every sample is solved with the HotSpot-matched
StackModel (die -> TIM -> spreader -> sink -> ambient).

A problem is a die power map plus ten package scalars:

    side        die side length                 [m]
    t_die       die thickness                   [m]
    k_die       die conductivity                [W/(m K)]
    t_tim, k_tim                TIM             [m], [W/(m K)]
    t_spr, side_spr             Cu spreader     [m], [m]
    t_sink, side_sink           Cu sink base    [m], [m]
    r_convec    sink to ambient (whole sink)    [K/W]

Network representation
----------------------
Input (C_in, N, N), channels in INPUT_CHANNELS order:
    0 Q         power density / Q_REF (100 W/cm^2)
    1..10       log(param / reference), broadcast as constant planes
Output (1, N, N): die temperature rise / DT_REF.

The physics is linear in power, so with normalize_power=True (default in the
loader) Q and the target are both divided by s = mean(Q); predictions map back
exactly with y * s * DT_REF. The scalars are also returned on their own
(`params_vector`) for architectures that take them through a separate MLP.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .constants import DT_REF, W_PER_CM2
from .layouts import FAMILIES, GeneratorConfig, sample_power
from .stack import Layer, Stack, StackModel, refine_stack

FORMAT_VERSION = 2
Q_REF = 100.0 * W_PER_CM2           # W/m^2

# name, reference value (log(value/ref) is the network channel)
PARAMS = (
    ("side", 10e-3),
    ("t_die", 200e-6),
    ("k_die", 130.0),
    ("t_tim", 20e-6),
    ("k_tim", 4.0),
    ("t_spr", 1e-3),
    ("side_spr", 30e-3),
    ("t_sink", 6.9e-3),
    ("side_sink", 60e-3),
    ("r_convec", 0.1),
)
PARAM_NAMES = tuple(p for p, _ in PARAMS)
PARAM_REFS = np.array([r for _, r in PARAMS])
INPUT_CHANNELS = ("Q",) + tuple(f"log_{p}" for p in PARAM_NAMES)
OUTPUT_CHANNELS = ("theta",)


def hotspot_params(side=16e-3, t_die=150e-6, k_die=130.0) -> dict:
    """HotSpot 6 example1 package (the one we validated against)."""
    return dict(side=side, t_die=t_die, k_die=k_die, t_tim=20e-6, k_tim=4.0, t_spr=1e-3,
                side_spr=30e-3, t_sink=6.9e-3, side_sink=60e-3, r_convec=0.1)


def make_stack(p: dict, sublayers: bool = False) -> Stack:
    """sublayers=True splits the die, spreader and sink (stack.refine_stack): closer to 3D, slower."""
    s = Stack(layers=[Layer("die", p["t_die"], p["k_die"]),
                      Layer("tim", p["t_tim"], p["k_tim"]),
                      Layer("spreader", p["t_spr"], 400.0, side=p["side_spr"]),
                      Layer("sink", p["t_sink"], 400.0, side=p["side_sink"])],
              r_convec=p["r_convec"])
    return refine_stack(s) if sublayers else s


# --------------------------------------------------------------------------- problem
@dataclass
class PackageProblem:
    q: np.ndarray                   # (N, N) die power density [W/m^2]
    params: dict                    # PARAM_NAMES -> SI value
    T_amb: float = 25.0
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.q = np.asarray(self.q, dtype=np.float64)
        missing = set(PARAM_NAMES) - set(self.params)
        if missing:
            raise ValueError(f"missing package params {sorted(missing)}")
        p = self.params
        if not (p["side"] < p["side_spr"] <= p["side_sink"]):
            raise ValueError("need die side < spreader side <= sink side")

    @property
    def n(self) -> int:
        return self.q.shape[0]

    @property
    def side(self) -> float:
        return self.params["side"]

    def power_per_cell(self) -> np.ndarray:
        return self.q * (self.side / self.n) ** 2

    def total_power(self) -> float:
        return float(self.power_per_cell().sum())

    def params_vector(self) -> np.ndarray:
        """log(param / reference), in PARAM_NAMES order."""
        return np.log(np.array([self.params[k] for k in PARAM_NAMES]) / PARAM_REFS)

    def model(self, **kw) -> StackModel:
        return StackModel(make_stack(self.params), self.side, self.side, self.n, self.n, **kw)

    def to_network_input(self, dtype=np.float32) -> np.ndarray:
        x = np.empty((len(INPUT_CHANNELS), self.n, self.n), dtype=dtype)
        x[0] = self.q / Q_REF
        x[1:] = self.params_vector()[:, None, None]
        return x


def solve_package(problem: PackageProblem, model: StackModel | None = None) -> np.ndarray:
    """Die temperature rise [K], (N, N)."""
    model = model or problem.model()
    return model.die_rise(problem.power_per_cell())


# --------------------------------------------------------------------------- sampling
@dataclass
class PackageConfig:
    """Ranges for the package scalars. (lo, hi) pairs are log-uniform."""
    side_mm: tuple = (2.0, 20.0)
    t_die_um: tuple = (50.0, 775.0)
    k_die: tuple = (100.0, 150.0)            # doped / hot Si is below 148
    t_tim_um: tuple = (10.0, 100.0)
    k_tim: tuple = (1.0, 10.0)               # grease .. solder / indium
    t_spr_mm: tuple = (0.5, 3.0)
    side_spr_over_die: tuple = (1.5, 4.0)    # spreader side / die side
    t_sink_mm: tuple = (3.0, 10.0)
    side_sink_over_spr: tuple = (1.2, 2.5)
    r_convec: tuple = (0.05, 0.5)            # good forced air .. passive

    def to_dict(self) -> dict:
        return asdict(self)


# Large dies (CPU chiplets to reticle-size GPUs): lidded packages with solder or
# liquid-metal TIM, a spreader not much larger than the die, and cooling from a
# big air sink down to a liquid cold plate.
LARGE_PACKAGE = PackageConfig(
    side_mm=(10.0, 32.0),
    t_die_um=(300.0, 775.0),
    k_tim=(3.0, 40.0),
    t_tim_um=(20.0, 100.0),
    t_spr_mm=(1.0, 4.0),
    side_spr_over_die=(1.2, 2.5),
    t_sink_mm=(3.0, 10.0),
    side_sink_over_spr=(1.2, 2.0),
    r_convec=(0.015, 0.2),
)
PACKAGE_PRESETS = {"default": PackageConfig(), "large": LARGE_PACKAGE}


def _lu(rng, lo_hi):
    lo, hi = lo_hi
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def sample_params(rng: np.random.Generator, cfg: PackageConfig) -> dict:
    side = _lu(rng, cfg.side_mm) * 1e-3
    side_spr = side * _lu(rng, cfg.side_spr_over_die)
    return dict(side=side, t_die=_lu(rng, cfg.t_die_um) * 1e-6, k_die=_lu(rng, cfg.k_die),
                t_tim=_lu(rng, cfg.t_tim_um) * 1e-6, k_tim=_lu(rng, cfg.k_tim),
                t_spr=_lu(rng, cfg.t_spr_mm) * 1e-3, side_spr=side_spr,
                t_sink=_lu(rng, cfg.t_sink_mm) * 1e-3,
                side_sink=side_spr * _lu(rng, cfg.side_sink_over_spr),
                r_convec=_lu(rng, cfg.r_convec))


def sample_power_map(rng, gcfg: GeneratorConfig, meta: dict) -> np.ndarray:
    family = gcfg.family if gcfg.family != "random" else str(rng.choice(FAMILIES))
    meta["family"] = family
    return sample_power(rng, gcfg, family, meta)


# --------------------------------------------------------------------------- dataset
def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    return o


_BLOCKS, _PATTERNS = {}, {}


def _blocks(root):
    """Real placed designs, loaded once per worker process."""
    if root not in _BLOCKS:
        from .real_maps import load_blocks
        _BLOCKS[root] = load_blocks(root)
    return _BLOCKS[root]


def _patterns(root):
    """Mean-1 power patterns of real blocks, for SoC logic-tile texture."""
    if root not in _PATTERNS:
        from .soc import block_patterns
        _PATTERNS[root] = block_patterns(_blocks(root))
    return _PATTERNS[root]


def with_die_side(params: dict, side: float) -> dict:
    """Same package scaled to a new die side (spreader / sink keep their ratios)."""
    r = side / params["side"]
    return {**params, "side": side, "side_spr": params["side_spr"] * r, "side_sink": params["side_sink"] * r}


def _package_worker(args):
    """One package: sample params, factor once, solve `maps` power maps.
    With a real-design source each map is a composed die with its own size, so
    the package is rescaled to it and factored per map."""
    pkg_id, seed, pcfg_d, gcfg_d, maps, source, soc_d, sub = args
    rng = np.random.default_rng(seed)
    pcfg, gcfg = PackageConfig(**pcfg_d), GeneratorConfig(**gcfg_d)
    base = sample_params(rng, pcfg)
    n = gcfg.resolution
    model, params, t_build = None, base, 0.0
    soc = gcfg.family == "soc"
    if soc:
        from .soc import SocConfig, sample_soc
        soc_cfg = SocConfig(**{**(soc_d or {}), "resolution": n})
        patterns = _patterns(source) if source else None
    if source is None or soc:
        t0 = time.perf_counter()
        model = StackModel(make_stack(params, sub), params["side"], params["side"], n, n)
        t_build = time.perf_counter() - t0
    recs = []
    for j in range(maps):
        meta = {}
        if soc:
            q = sample_soc(rng, params["side"], soc_cfg, meta, patterns)
        elif source is None:
            q = sample_power_map(rng, gcfg, meta)
        else:
            from .real_maps import ComposeConfig, compose_die
            q, side, meta = compose_die(rng, _blocks(source), ComposeConfig(resolution=n))
            params = with_die_side(base, side)
            t0 = time.perf_counter()
            model = StackModel(make_stack(params, sub), side, side, n, n)
            t_build = time.perf_counter() - t0
        prob = PackageProblem(q=q, params=params, T_amb=gcfg.T_amb)
        t1 = time.perf_counter()
        theta = solve_package(prob, model)
        recs.append({
            "q": q.astype(np.float32), "theta": theta.astype(np.float32),
            "params": np.array([params[k] for k in PARAM_NAMES]),
            "T_amb": gcfg.T_amb, "package": pkg_id, "seed": seed, "map": j,
            "meta": _jsonable({"package": pkg_id, "seed": seed, "map": j, **meta,
                               "params": params, "n_dofs": model.n,
                               "build_s": t_build, "solve_s": time.perf_counter() - t1,
                               "peak_rise_K": float(theta.max()),
                               "total_power_W": prob.total_power()}),
        })
    return recs


def write_package_dataset(out_dir, n_packages: int, maps_per_package: int = 8, *,
                          pcfg: PackageConfig | None = None, gcfg: GeneratorConfig | None = None,
                          seed: int = 0, workers: int | None = None, shard_size: int = 256,
                          progress: bool = True, source: str | None = None,
                          soc: dict | None = None, sublayers: bool = False) -> Path:
    """n_packages * maps_per_package samples. Package i uses seed + i, so any
    sample is reproducible from (configs, seed, package, map).

    source=None draws synthetic power maps; a directory of dump_power.tcl
    outputs composes dies from real placed designs instead (die side then
    comes from the composition, not from pcfg.side_mm).

    gcfg.family="soc" draws industry-scale floorplans (thermal_op.soc) at the
    package's die size; `soc` overrides SocConfig fields, and `source`, if
    given, supplies real block patterns for logic-tile texture.

    sublayers=True labels with the sublayered solver (stack.refine_stack)."""
    pcfg, gcfg = pcfg or PackageConfig(), gcfg or GeneratorConfig()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "dataset.json").exists():
        raise FileExistsError(f"{out} already holds a dataset; pick a new directory")
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    src = str(Path(source).resolve()) if source else None
    jobs = [(i, seed + i, pcfg.to_dict(), gcfg.to_dict(), maps_per_package, src, soc, sublayers) for i in range(n_packages)]
    total = n_packages * maps_per_package

    shards, buf, done, t0 = [], [], 0, time.perf_counter()
    meta_f = open(out / "meta.jsonl", "w", encoding="utf-8")

    def flush():
        name = f"shard_{len(shards):05d}.npz"
        np.savez_compressed(
            out / name,
            q=np.stack([r["q"] for r in buf]), theta=np.stack([r["theta"] for r in buf]),
            params=np.stack([r["params"] for r in buf]),
            T_amb=np.array([r["T_amb"] for r in buf]), package=np.array([r["package"] for r in buf]),
            seed=np.array([r["seed"] for r in buf]), map=np.array([r["map"] for r in buf]))
        shards.append({"file": name, "count": len(buf)})
        buf.clear()

    ctx = get_context("spawn")
    pool = ctx.Pool(workers) if workers > 1 else None
    try:
        it = pool.imap(_package_worker, jobs) if pool else map(_package_worker, jobs)
        for recs in it:
            for rec in recs:
                meta_f.write(json.dumps(rec.pop("meta")) + "\n")
                buf.append(rec)
                if len(buf) == shard_size:
                    flush()
            done += len(recs)
            if progress and (done % 200 < maps_per_package or done == total):
                el = time.perf_counter() - t0
                print(f"  {done}/{total} samples  {done / el:.1f}/s  elapsed {el:.0f}s", flush=True)
        if buf:
            flush()
    finally:
        if pool:
            pool.close(), pool.join()
        meta_f.close()

    info = {
        "format_version": FORMAT_VERSION, "model": "stack", "power_source": src or "synthetic",
        "n_samples": total, "n_packages": n_packages, "maps_per_package": maps_per_package,
        "resolution": gcfg.resolution, "seed_start": seed, "sublayers": sublayers,
        "input_channels": list(INPUT_CHANNELS), "output_channels": list(OUTPUT_CHANNELS),
        "param_names": list(PARAM_NAMES), "param_refs": PARAM_REFS.tolist(),
        "q_ref_w_m2": Q_REF, "dt_ref_k": DT_REF,
        "package_config": pcfg.to_dict(), "power_config": _jsonable(gcfg.to_dict()),
        "soc_config": _jsonable(soc) if gcfg.family == "soc" else None,
        "shards": shards, "generation_seconds": time.perf_counter() - t0,
    }
    (out / "dataset.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return out


def _relabel_worker(args):
    """Samples sharing one package: factor the sublayered model once, solve each power map and,
    with `beta`, the two adjoint gradient targets of gradients.py."""
    params_row, q, seeds, beta = args
    p = dict(zip(PARAM_NAMES, map(float, params_row)))
    n = q.shape[1]
    model = StackModel(make_stack(p, True), p["side"], p["side"], n, n)
    cell = (p["side"] / n) ** 2
    theta = np.stack([model.die_rise(m.astype(np.float64) * cell) for m in q]).astype(np.float32)
    if beta is None:
        return theta, None, None
    from .gradients import package_gradients
    return (theta, *package_gradients(model, theta, seeds, beta))


def relabel_dataset(src, dst, beta: float | None = None, workers: int | None = None, log=print) -> Path:
    """Copy a package dataset with its temperatures re-solved by the sublayered model.

    Power maps, packages and order stay the same. The old gradients belong to the old solver, so
    they are not copied; give `beta` to compute new ones from the same factorizations.
    Interrupted runs resume by shard."""
    src, dst = Path(src), Path(dst)
    info = json.loads((src / "dataset.json").read_text(encoding="utf-8"))
    if info.get("model") != "stack":
        raise ValueError(f"{src} is not a package dataset")
    if (dst / "dataset.json").exists():
        return dst
    dst.mkdir(parents=True, exist_ok=True)
    workers = workers or max(1, os.cpu_count() or 1)
    pool = get_context("spawn").Pool(workers) if workers > 1 else None
    t0, done, diff = time.perf_counter(), 0, []
    try:
        for s in info["shards"]:
            z = np.load(src / s["file"])
            old = z["theta"]
            if (dst / s["file"]).exists():
                theta = np.load(dst / s["file"])["theta"]
            else:
                q, params, groups = z["q"], z["params"], {}
                for i, r in enumerate(params):
                    groups.setdefault(tuple(r), []).append(i)
                idx = list(groups.values())
                seeds = z["seed"].astype(np.int64) * 64 + z["map"].astype(np.int64)    # as in write_gradients
                jobs = [(params[g[0]], q[g], seeds[g], beta) for g in idx]
                theta, peak, rand = (np.empty(old.shape, np.float32) for _ in range(3))
                for g, (th, pk, rd) in zip(idx, pool.imap(_relabel_worker, jobs) if pool else map(_relabel_worker, jobs)):
                    theta[g] = th
                    if beta is not None:
                        peak[g], rand[g] = pk, rd
                if beta is not None:
                    np.savez_compressed(dst / ("grad_" + s["file"].split("_", 1)[1]), peak=peak, rand=rand)
                tmp = dst / (s["file"] + ".tmp.npz")
                np.savez_compressed(tmp, **{**{k: z[k] for k in z.files}, "theta": theta})
                os.replace(tmp, dst / s["file"])
            diff.append(theta.max((1, 2)) / old.max((1, 2)) - 1)
            done += len(old)
            log(f"  relabeled {done}/{info['n_samples']}  peaks {100 * np.concatenate(diff).mean():+.1f}% on average"
                f"  ({time.perf_counter() - t0:.0f}s)")
    finally:
        if pool:
            pool.close(), pool.join()
    if beta is not None:
        from .gradients import write_gradients
        write_gradients(dst, beta=beta, workers=1, progress=False, info={**info, "sublayers": True})  # fills any gap
    info.update(sublayers=True, relabeled_from=src.name)
    (dst / "dataset.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return dst


# --------------------------------------------------------------------------- loading
def load_package_raw(data_dir) -> dict:
    d = Path(data_dir)
    info = json.loads((d / "dataset.json").read_text(encoding="utf-8"))
    parts = [np.load(d / s["file"]) for s in info["shards"]]
    raw = {k: np.concatenate([p[k] for p in parts]) for k in parts[0].files}
    raw["info"] = info
    return raw


def package_problem_at(raw: dict, i: int) -> PackageProblem:
    return PackageProblem(q=raw["q"][i], params=dict(zip(PARAM_NAMES, map(float, raw["params"][i]))),
                          T_amb=float(raw["T_amb"][i]))


def package_network_arrays(raw: dict, normalize_power: bool = True):
    """x (B, 11, N, N), y (B, 1, N, N), scale (B,), params (B, 10) [log, referenced].

    With normalize_power, x[:, 0] and y are divided by scale = mean(Q); recover
    kelvin as y_pred * scale * DT_REF.
    """
    q = raw["q"].astype(np.float32) / Q_REF
    th = raw["theta"].astype(np.float32) / DT_REF
    pv = np.log(raw["params"] / PARAM_REFS).astype(np.float32)
    B, N = q.shape[0], q.shape[1]
    s = q.reshape(B, -1).mean(1) if normalize_power else np.ones(B, np.float32)
    s = np.where(s > 0, s, 1.0).astype(np.float32)
    x = np.empty((B, len(INPUT_CHANNELS), N, N), np.float32)
    x[:, 0] = q / s[:, None, None]
    x[:, 1:] = pv[:, :, None, None]
    y = (th / s[:, None, None])[:, None]
    return x, y, s, pv


def make_package_torch_dataset(data_dir, normalize_power: bool = True):
    import torch
    from torch.utils.data import TensorDataset

    x, y, s, pv = package_network_arrays(load_package_raw(data_dir), normalize_power)
    return TensorDataset(*(torch.from_numpy(a) for a in (x, y, s, pv)))

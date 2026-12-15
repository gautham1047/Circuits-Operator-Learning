"""Dataset generation (parallel, reproducible, sharded .npz) and loading.

On-disk layout of a dataset directory:

    dataset.json          config, resolution, channel names, sample count, shard list
    shard_00000.npz       raw SI fields for up to `shard_size` samples:
                            q, k, h (B, N, N) float32, mask (B, N, N) bool,
                            side, thickness, T_amb (B,) float64,
                            theta (B, N, N) float32, seed (B,) int64
    meta.jsonl            one JSON line per sample: seed, generator meta, solver info

Raw physical fields are stored (not network tensors), so the network
representation can change without regenerating data. Each sample is fully
determined by (config, seed), so any sample can be regenerated exactly.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .layouts import GeneratorConfig, generate_problem
from .representation import INPUT_CHANNELS, OUTPUT_CHANNELS, ThermalProblem, ThermalSolution
from .solver import solve

FORMAT_VERSION = 1


def _to_jsonable(o):
    if isinstance(o, dict):
        return {k: _to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_to_jsonable(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    return o


def generate_sample(seed: int, cfg: GeneratorConfig, refine: int = 2, method: str = "direct",
                    scheme: str = "fvm"):
    """Build and solve the problem for one seed. Returns (problem, solution)."""
    rng = np.random.default_rng(seed)
    problem = generate_problem(rng, cfg)
    return problem, solve(problem, refine=refine, method=method, scheme=scheme)


def _worker(args):
    seed, cfg_dict, refine, method, scheme = args
    cfg = GeneratorConfig(**cfg_dict)
    p, s = generate_sample(seed, cfg, refine, method, scheme)
    return {
        "seed": seed,
        "q": p.q.astype(np.float32), "k": p.k.astype(np.float32), "h": p.h.astype(np.float32),
        "mask": p.mask, "side": p.side, "thickness": p.thickness, "T_amb": p.T_amb,
        "theta": s.theta.astype(np.float32),
        "meta": _to_jsonable({"seed": seed, **p.meta, "solver": s.info,
                              "peak_rise_K": s.peak_rise(), "total_power_W": p.total_power()}),
    }


def _write_shard(path: Path, recs: list):
    np.savez_compressed(
        path,
        q=np.stack([r["q"] for r in recs]), k=np.stack([r["k"] for r in recs]),
        h=np.stack([r["h"] for r in recs]), mask=np.stack([r["mask"] for r in recs]),
        theta=np.stack([r["theta"] for r in recs]),
        side=np.array([r["side"] for r in recs]), thickness=np.array([r["thickness"] for r in recs]),
        T_amb=np.array([r["T_amb"] for r in recs]), seed=np.array([r["seed"] for r in recs]),
    )


def write_dataset(out_dir, n_samples: int, cfg: GeneratorConfig, *, seed: int = 0,
                  refine: int = 2, method: str = "direct", scheme: str = "fvm",
                  workers: int | None = None,
                  shard_size: int = 256, progress: bool = True) -> Path:
    """Generate `n_samples` samples with seeds seed, seed+1, ... into out_dir."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "dataset.json").exists():
        raise FileExistsError(f"{out} already holds a dataset; pick a new directory")
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    jobs = [(seed + i, cfg.to_dict(), refine, method, scheme) for i in range(n_samples)]

    shards, buf, done, t0 = [], [], 0, time.perf_counter()
    meta_f = open(out / "meta.jsonl", "w", encoding="utf-8")

    def flush():
        name = f"shard_{len(shards):05d}.npz"
        _write_shard(out / name, buf)
        shards.append({"file": name, "count": len(buf)})
        buf.clear()

    # "spawn" works the same on Windows, macOS and Linux.
    ctx = get_context("spawn")
    with ctx.Pool(workers) if workers > 1 else _Serial() as pool:
        for rec in pool.imap(_worker, jobs, chunksize=4):
            meta_f.write(json.dumps(rec.pop("meta")) + "\n")
            buf.append(rec)
            done += 1
            if len(buf) == shard_size:
                flush()
            if progress and (done % 50 == 0 or done == n_samples):
                el = time.perf_counter() - t0
                print(f"  {done}/{n_samples} samples  {done / el:.1f}/s  elapsed {el:.0f}s", flush=True)
        if buf:
            flush()
    meta_f.close()

    info = {
        "format_version": FORMAT_VERSION,
        "n_samples": n_samples,
        "resolution": cfg.resolution,
        "seed_start": seed,
        "refine": refine,
        "method": method,
        "scheme": scheme,
        "input_channels": list(INPUT_CHANNELS),
        "output_channels": list(OUTPUT_CHANNELS),
        "generator": _to_jsonable(cfg.to_dict()),
        "shards": shards,
        "generation_seconds": time.perf_counter() - t0,
    }
    (out / "dataset.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return out


class _Serial:
    """Stand-in for a Pool when workers == 1 (easier debugging)."""

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def imap(self, f, it, chunksize=1):
        return map(f, it)


# --------------------------------------------------------------------------- loading
def load_raw(data_dir) -> dict:
    """Concatenate every shard into one dict of arrays (raw SI fields)."""
    d = Path(data_dir)
    info = json.loads((d / "dataset.json").read_text(encoding="utf-8"))
    parts = [np.load(d / s["file"]) for s in info["shards"]]
    raw = {key: np.concatenate([p[key] for p in parts]) for key in parts[0].files}
    raw["info"] = info
    return raw


def problem_at(raw: dict, i: int) -> ThermalProblem:
    return ThermalProblem(side=float(raw["side"][i]), thickness=float(raw["thickness"][i]),
                          q=raw["q"][i], k=raw["k"][i], h=raw["h"][i], mask=raw["mask"][i],
                          T_amb=float(raw["T_amb"][i]))


def solution_at(raw: dict, i: int) -> ThermalSolution:
    return ThermalSolution(theta=raw["theta"][i].astype(np.float64), T_amb=float(raw["T_amb"][i]))


def to_network_arrays(raw: dict, normalize_power: bool = True):
    """Build network tensors for the whole dataset.

    Returns x (B, 4, N, N), y (B, 1, N, N), scale (B,) float32.

    The PDE is linear in q, so with normalize_power=True each sample's Q channel
    and target are divided by the same factor s = mean(Q_hat over the die). The
    network then sees O(1) inputs and outputs regardless of total power, and a
    prediction is mapped back exactly with y_pred * s (see from_network_output).
    """
    B = len(raw["side"])
    xs, ys, ss = [], [], []
    for i in range(B):
        p, s = problem_at(raw, i), solution_at(raw, i)
        x, y = p.to_network_input(), s.to_network_target()
        sc = float(x[3][p.mask].mean()) if normalize_power else 1.0
        sc = sc if sc > 0 else 1.0
        x[3] /= sc
        y /= sc
        xs.append(x), ys.append(y), ss.append(sc)
    return np.stack(xs), np.stack(ys), np.asarray(ss, dtype=np.float32)


def make_torch_dataset(data_dir, normalize_power: bool = True):
    """torch TensorDataset of (x, y, scale). Imports torch lazily."""
    import torch
    from torch.utils.data import TensorDataset

    x, y, s = to_network_arrays(load_raw(data_dir), normalize_power)
    return TensorDataset(torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(s))

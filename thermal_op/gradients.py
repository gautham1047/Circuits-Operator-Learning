"""Exact adjoint gradients as training targets (derivative-informed training).

A placer follows the gradient of a smooth peak temperature with respect to
each cell's power, so the operator must get that gradient right, not only the
temperature. For a fixed package the solver is linear, theta = R P with R
symmetric, so for any weighting w over the die cells

    d(w . theta) / dP = R w        [K/W],

which costs one back-substitution with the factorization already used for
theta. Two weightings are stored per sample:

    peak    w = softmax(beta * theta): the gradient of the smooth peak
            J = (1/beta) log sum exp(beta * theta), what the placer uses
    rand    w = white noise of unit RMS (seeded): a generic direction, so the
            model's whole Jacobian is constrained, not one row of it

Files sit next to a dataset's shards: grad_<shard>.npz with arrays
`peak`, `rand` (B, N, N) float32 in K/W, plus gradients.json.

In network units (x0 = q / (Q_REF s), y = theta / (DT_REF s)) the same
gradient of w . y with respect to x0 is  R w * A_cell * Q_REF / DT_REF, with
A_cell = (side / N)^2; `to_network` applies that factor.
"""

from __future__ import annotations

import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .constants import DT_REF
from .package import PARAM_NAMES, Q_REF, make_stack
from .stack import StackModel

FORMAT_VERSION = 1


def _softmax_weights(theta: np.ndarray, beta: float) -> np.ndarray:
    z = beta * (theta - theta.max())
    w = np.exp(z)
    return w / w.sum()


def rand_direction(seed: int, n: int) -> np.ndarray:
    return np.random.default_rng([int(seed), 7919]).standard_normal((n, n))


def package_gradients(model: StackModel, theta: np.ndarray, seeds, beta: float):
    """(peak, rand) gradient targets [K/W] of samples that share one factored model."""
    n = theta.shape[1]
    peak = np.stack([model.die_rise(_softmax_weights(t.astype(np.float64), beta)) for t in theta])
    rand = np.stack([model.die_rise(rand_direction(s, n)) for s in seeds])
    return peak.astype(np.float32), rand.astype(np.float32)


def _group_worker(args):
    """All samples of one package (identical params): factor once, two adjoint solves each."""
    params_row, q, theta, seeds, beta, sub = args
    p = dict(zip(PARAM_NAMES, map(float, params_row)))
    n = q.shape[1]
    model = StackModel(make_stack(p, sub), p["side"], p["side"], n, n)
    return package_gradients(model, theta, seeds, beta)


def write_gradients(data_dir, beta: float = 2.0, workers: int | None = None, progress: bool = True,
                    log=print, info: dict | None = None) -> Path:
    """Add grad_*.npz next to every shard of a package dataset (skips shards already done)."""
    d = Path(data_dir)
    info = info or json.loads((d / "dataset.json").read_text(encoding="utf-8"))
    meta_path = d / "gradients.json"
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        if old["beta"] != beta:
            raise ValueError(f"{d} has gradients for beta={old['beta']}, not {beta}")
    workers = workers or max(1, os.cpu_count() or 1)
    ctx = get_context("spawn")
    pool = ctx.Pool(workers) if workers > 1 else None
    t0, done, total = time.perf_counter(), 0, info["n_samples"]
    try:
        for s in info["shards"]:
            out = d / ("grad_" + s["file"].split("_", 1)[1])
            if out.exists():
                done += s["count"]
                continue
            z = np.load(d / s["file"])
            q, theta, params = z["q"], z["theta"], z["params"]
            # a sample-unique seed for the random direction: package seed * 64 + map index
            seeds = z["seed"].astype(np.int64) * 64 + z["map"].astype(np.int64)
            keys = [tuple(r) for r in params]
            groups = {}
            for i, k in enumerate(keys):
                groups.setdefault(k, []).append(i)
            idx = list(groups.values())
            jobs = [(params[g[0]], q[g], theta[g], seeds[g], beta, bool(info.get("sublayers"))) for g in idx]
            it = pool.imap(_group_worker, jobs) if pool else map(_group_worker, jobs)
            peak, rand = np.empty(q.shape, np.float32), np.empty(q.shape, np.float32)
            for g, (pk, rd) in zip(idx, it):
                peak[g], rand[g] = pk, rd
            tmp = out.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, peak=peak, rand=rand)
            os.replace(tmp, out)
            done += len(q)
            if progress:
                el = time.perf_counter() - t0
                log(f"  gradients {done}/{total}  ({el:.0f}s)")
    finally:
        if pool:
            pool.close(), pool.join()
    meta_path.write_text(json.dumps({"format_version": FORMAT_VERSION, "beta": beta,
                                     "units": "K/W", "kinds": ["peak", "rand"]}, indent=2))
    return d


def has_gradients(data_dir) -> bool:
    return (Path(data_dir) / "gradients.json").exists()


def load_gradients(data_dir):
    """(peak, rand, beta), raw K/W, in shard order."""
    d = Path(data_dir)
    info = json.loads((d / "dataset.json").read_text(encoding="utf-8"))
    meta = json.loads((d / "gradients.json").read_text())
    parts = [np.load(d / ("grad_" + s["file"].split("_", 1)[1])) for s in info["shards"]]
    return (np.concatenate([p["peak"] for p in parts]), np.concatenate([p["rand"] for p in parts]),
            float(meta["beta"]))


def to_network(g: np.ndarray, side: np.ndarray) -> np.ndarray:
    """K/W gradients -> d(w . y)/d x0 in network units (independent of the power scale s)."""
    n = g.shape[-1]
    a_cell = (side / n) ** 2
    return (g * (a_cell * Q_REF / DT_REF)[:, None, None]).astype(np.float32)

"""Training, checkpoint/resume and evaluation for the thermal operator.

Designed for interruptible runs (Colab): `train()` writes `last.pt` every few
minutes and at each epoch end, `best.pt` on validation improvement, and
`history.json`; calling it again with the same `out_dir` resumes from
`last.pt`. All metrics are reported in kelvin of die temperature rise.

Splits are by package (all maps that share a package go to the same side),
so validation never sees a package it trained on.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from .constants import DT_REF
from .models import build_model, count_params
from .package import load_package_raw, package_network_arrays


# --------------------------------------------------------------------------- data
@dataclass
class Arrays:
    x: np.ndarray        # (B, 11, N, N) float32, power-normalized
    y: np.ndarray        # (B, 1, N, N)
    scale: np.ndarray    # (B,)  y * scale * DT_REF = kelvin
    group: np.ndarray    # (B,)  package id, unique across the datasets loaded together

    def __len__(self):
        return len(self.scale)

    def subset(self, idx):
        return Arrays(self.x[idx], self.y[idx], self.scale[idx], self.group[idx])

    @property
    def theta_k(self):
        return self.y[:, 0] * self.scale[:, None, None] * DT_REF


def load_arrays(dirs) -> Arrays:
    xs, ys, ss, gs, off = [], [], [], [], 0
    for d in ([dirs] if isinstance(dirs, (str, Path)) else dirs):
        raw = load_package_raw(d)
        x, y, s, _ = package_network_arrays(raw)
        g = raw["package"].astype(np.int64)
        xs.append(x), ys.append(y), ss.append(s), gs.append(g + off)
        off += int(g.max()) + 1
    return Arrays(np.concatenate(xs), np.concatenate(ys), np.concatenate(ss), np.concatenate(gs))


def split_by_group(a: Arrays, frac: float, seed: int = 0):
    groups = np.unique(a.group)
    rng = np.random.default_rng(seed)
    pick = set(rng.choice(groups, size=max(1, int(round(frac * len(groups)))), replace=False).tolist())
    m = np.array([g in pick for g in a.group])
    return a.subset(np.flatnonzero(~m)), a.subset(np.flatnonzero(m))


# --------------------------------------------------------------------------- metrics
def rel_l2(pred, true):
    b = pred.shape[0]
    return (torch.linalg.vector_norm((pred - true).reshape(b, -1), dim=1)
            / torch.linalg.vector_norm(true.reshape(b, -1), dim=1).clamp_min(1e-12))


@torch.no_grad()
def predict(model, a: Arrays, device, batch: int = 64) -> np.ndarray:
    """Predicted die temperature rise in kelvin, (B, N, N)."""
    model.eval()
    out = []
    for i in range(0, len(a), batch):
        xb = torch.from_numpy(a.x[i:i + batch]).to(device)
        out.append(model(xb).float().cpu().numpy()[:, 0])
    return np.concatenate(out) * a.scale[:, None, None] * DT_REF


def metrics_k(pred_k: np.ndarray, true_k: np.ndarray) -> dict:
    err = pred_k - true_k
    b = len(err)
    peak_err = np.abs(pred_k.reshape(b, -1).max(1) - true_k.reshape(b, -1).max(1))
    rel = np.linalg.norm(err.reshape(b, -1), axis=1) / np.linalg.norm(true_k.reshape(b, -1), axis=1)
    peak_true = true_k.reshape(b, -1).max(1)
    return {
        "n": int(b),
        "mae_K": float(np.abs(err).mean()),
        "max_abs_K_mean": float(np.abs(err).reshape(b, -1).max(1).mean()),
        "max_abs_K_worst": float(np.abs(err).max()),
        "peak_err_K_mean": float(peak_err.mean()),
        "peak_err_K_p95": float(np.percentile(peak_err, 95)),
        "peak_err_rel_mean": float((peak_err / np.maximum(peak_true, 1e-9)).mean()),
        "rel_l2_mean": float(rel.mean()),
        "peak_true_K_median": float(np.median(peak_true)),
    }


def evaluate(model, a: Arrays, device) -> dict:
    return metrics_k(predict(model, a, device), a.theta_k)


# --------------------------------------------------------------------------- training
@dataclass
class TrainConfig:
    model: str = "fno"
    model_kw: dict = field(default_factory=dict)
    epochs: int = 100
    batch: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-4
    val_frac: float = 0.1
    seed: int = 0
    amp: bool = True                 # bf16/fp16 autocast on CUDA
    ckpt_minutes: float = 5.0
    max_hours: float | None = None   # stop cleanly before a session limit


def _save(obj, path: Path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)            # atomic: a disconnect never leaves a half-written checkpoint


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck["cfg"]
    m = build_model(cfg["model"], **cfg["model_kw"]).to(device)
    m.load_state_dict(ck["model"])
    m.eval()
    return m, ck


def train(cfg: TrainConfig, train_dirs, out_dir, device=None, log=print) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(cfg.seed)

    data = load_arrays(train_dirs)
    tr, va = split_by_group(data, cfg.val_frac, cfg.seed)
    log(f"train {len(tr)}  val {len(va)}  device {device}")

    model = build_model(cfg.model, **cfg.model_kw).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = math.ceil(len(tr) / cfg.batch)
    total_steps = cfg.epochs * steps_per_epoch

    def lr_at(step):
        """Linear warm-up (5%) then cosine to 1% of cfg.lr. Computed from the
        current cfg, so a resumed run may change the number of epochs."""
        w = max(1, int(0.05 * total_steps))
        if step < w:
            return cfg.lr * (step + 1) / w
        t = min(1.0, (step - w) / max(1, total_steps - w))
        return cfg.lr * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * t)))
    state = {"epoch": 0, "step": 0, "best_val": float("inf"), "history": []}

    last = out / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]), opt.load_state_dict(ck["opt"])
        state = ck["state"]
        torch.set_rng_state(ck["rng"])
        log(f"resumed from epoch {state['epoch']} step {state['step']}  best val {state['best_val']:.4g}")
    log(f"{cfg.model}: {count_params(model) / 1e6:.2f} M parameters")

    use_amp = cfg.amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    xt, yt = torch.from_numpy(tr.x), torch.from_numpy(tr.y)

    def checkpoint(path):
        _save({"model": model.state_dict(), "opt": opt.state_dict(),
               "state": state, "rng": torch.get_rng_state(), "cfg": asdict(cfg)}, path)

    t_start, t_ck = time.time(), time.time()
    while state["epoch"] < cfg.epochs:
        ep = state["epoch"]
        model.train()
        g = torch.Generator().manual_seed(cfg.seed * 100003 + ep)
        perm = torch.randperm(len(tr), generator=g)
        done_in_epoch = state["step"] - ep * steps_per_epoch     # resume mid-epoch
        tot, nb, t0 = 0.0, 0, time.time()
        for bi in range(done_in_epoch, steps_per_epoch):
            idx = perm[bi * cfg.batch:(bi + 1) * cfg.batch]
            xb, yb = xt[idx].to(device, non_blocking=True), yt[idx].to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                pred = model(xb)
            loss = rel_l2(pred.float(), yb).mean()
            for pg in opt.param_groups:
                pg["lr"] = lr_at(state["step"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            state["step"] += 1
            tot, nb = tot + loss.item(), nb + 1
            if time.time() - t_ck > cfg.ckpt_minutes * 60:
                checkpoint(last)
                t_ck = time.time()
            if cfg.max_hours and time.time() - t_start > cfg.max_hours * 3600:
                checkpoint(last)
                log("time budget reached; checkpoint saved, rerun to resume")
                return state
        vm = evaluate(model, va, device)
        state["epoch"] += 1
        rec = {"epoch": state["epoch"], "train_rel_l2": tot / max(nb, 1), "val": vm,
               "lr": opt.param_groups[0]["lr"], "epoch_s": time.time() - t0}
        state["history"].append(rec)
        if vm["rel_l2_mean"] < state["best_val"]:
            state["best_val"] = vm["rel_l2_mean"]
            checkpoint(out / "best.pt")
        checkpoint(last)
        t_ck = time.time()
        (out / "history.json").write_text(json.dumps(state["history"], indent=1))
        log(f"epoch {state['epoch']:3d}/{cfg.epochs}  train relL2 {rec['train_rel_l2']:.4f}  "
            f"val relL2 {vm['rel_l2_mean']:.4f}  peak err {vm['peak_err_K_mean']:.3f} K  "
            f"MAE {vm['mae_K']:.3f} K  ({rec['epoch_s']:.0f}s)")
    return state


# --------------------------------------------------------------------------- speed
def benchmark(model, n: int = 64, batch: int = 1, device=None, reps: int = 50) -> dict:
    """Seconds per sample for a forward pass and for forward + gradient of the
    smooth peak with respect to the input power map (what a placer needs)."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = model.to(device).eval()
    cin = model.lift.in_channels - 2 if hasattr(model, "lift") else model.down[0][0].in_channels - 2
    x = torch.randn(batch, cin, n, n, device=device)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    with torch.no_grad():
        for _ in range(5):
            model(x)
        sync()
        t = time.perf_counter()
        for _ in range(reps):
            model(x)
        sync()
        fwd = (time.perf_counter() - t) / reps / batch
    xg = x.clone().requires_grad_(True)
    for _ in range(3):
        torch.logsumexp(2.0 * model(xg).flatten(1), 1).sum().backward()
    sync()
    t = time.perf_counter()
    for _ in range(reps):
        xg.grad = None
        torch.logsumexp(2.0 * model(xg).flatten(1), 1).sum().backward()
    sync()
    grad = (time.perf_counter() - t) / reps / batch
    return {"device": str(device), "batch": batch, "forward_s": fwd, "forward_plus_grad_s": grad}


def export_model(ckpt_path, out_path) -> int:
    """Weights + config only (no optimizer state), small enough for git.
    Returns the file size in bytes."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    torch.save({"model": ck["model"], "cfg": ck["cfg"], "best_val_rel_l2": ck["state"]["best_val"],
                "epochs_trained": ck["state"]["epoch"]}, out_path)
    return Path(out_path).stat().st_size

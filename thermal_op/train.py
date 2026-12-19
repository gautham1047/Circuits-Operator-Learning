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
from .package import PARAM_REFS, Q_REF, load_package_raw


# --------------------------------------------------------------------------- data
@dataclass
class Arrays:
    """Network data, stored compactly.

    The 11-channel input is the power map plus 10 *constant* planes, so it is
    never materialized for the whole dataset (32k samples at 64x64 would be
    5.8 GB, twice over after the train/val split, which is more than Colab's
    RAM). Inputs are built per batch with `inputs()` / `torch_inputs()`.
    """
    q: np.ndarray        # (B, N, N) float32, Q / Q_REF / scale
    pv: np.ndarray       # (B, 10) float32, log(param / reference)
    y: np.ndarray        # (B, 1, N, N)
    scale: np.ndarray    # (B,)  y * scale * DT_REF = kelvin
    group: np.ndarray    # (B,)  package id, unique across the datasets loaded together

    def __len__(self):
        return len(self.scale)

    def subset(self, idx):
        return Arrays(self.q[idx], self.pv[idx], self.y[idx], self.scale[idx], self.group[idx])

    def inputs(self, idx=slice(None)) -> np.ndarray:
        """(b, 11, N, N) network input for the selected samples."""
        return build_inputs(torch.from_numpy(self.q[idx]), torch.from_numpy(self.pv[idx])).numpy()

    @property
    def x(self) -> np.ndarray:
        return self.inputs()

    @property
    def theta_k(self):
        return self.y[:, 0] * self.scale[:, None, None] * DT_REF


def build_inputs(q: torch.Tensor, pv: torch.Tensor) -> torch.Tensor:
    """q (b, N, N), pv (b, 10) -> (b, 11, N, N), on whatever device they are on."""
    b, n, m = q.shape
    return torch.cat([q[:, None], pv[:, :, None, None].expand(b, pv.shape[1], n, m)], dim=1)


def load_arrays(dirs, log=None) -> Arrays:
    qs, ps, ys, ss, gs, off = [], [], [], [], [], 0
    for d in ([dirs] if isinstance(dirs, (str, Path)) else dirs):
        t0 = time.time()
        raw = load_package_raw(d)
        q = raw["q"].astype(np.float32) / Q_REF
        B = q.shape[0]
        s = q.reshape(B, -1).mean(1)
        s = np.where(s > 0, s, 1.0).astype(np.float32)
        q /= s[:, None, None]
        y = (raw["theta"].astype(np.float32) / DT_REF / s[:, None, None])[:, None]
        pv = np.log(raw["params"] / PARAM_REFS).astype(np.float32)
        g = raw["package"].astype(np.int64)
        del raw
        qs.append(q), ps.append(pv), ys.append(y), ss.append(s), gs.append(g + off)
        off += int(g.max()) + 1
        if log:
            log(f"  loaded {B} samples from {d} in {time.time() - t0:.0f}s")
    cat = (lambda L: L[0]) if len(qs) == 1 else np.concatenate
    return Arrays(cat(qs), cat(ps), cat(ys), cat(ss), cat(gs))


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
        xb = build_inputs(torch.from_numpy(a.q[i:i + batch]).to(device),
                          torch.from_numpy(a.pv[i:i + batch]).to(device))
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
    log_seconds: float = 60.0        # progress line at least this often within an epoch
    max_hours: float | None = None   # stop cleanly before a session limit
    fit_to_budget: bool = False      # shrink epochs after epoch 1 so the run finishes within max_hours


def _save(obj, path: Path):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())         # push it through Google Drive's write cache
    os.replace(tmp, path)            # atomic: a disconnect never leaves a half-written checkpoint


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck["cfg"]
    m = build_model(cfg["model"], **cfg["model_kw"]).to(device)
    m.load_state_dict(ck["model"])
    m.eval()
    return m, ck


def file_logger(path):
    """print() with flush, also appended to `path` so progress survives a lost notebook output."""
    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    return log


def _fmt_s(s):
    s = int(s)
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


def train(cfg: TrainConfig, train_dirs, out_dir, device=None, log=None, init_from=None) -> dict:
    """init_from: weights (model.pt from export_model, or any checkpoint) to start a *new* run from;
    ignored once out_dir has its own last.pt. The optimizer starts fresh."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    log = log or file_logger(out / "train.log")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(cfg.seed)
    t_start = time.time()
    log(f"device {device}" + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else "")
        + f"; loading data from {list(train_dirs) if not isinstance(train_dirs, (str, Path)) else train_dirs}")

    data = load_arrays(train_dirs, log=log)
    tr, va = split_by_group(data, cfg.val_frac, cfg.seed)
    del data
    log(f"train {len(tr)}  val {len(va)}  (data ready in {time.time() - t_start:.0f}s)")

    model = build_model(cfg.model, **cfg.model_kw).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = math.ceil(len(tr) / cfg.batch)
    state = {"epoch": 0, "step": 0, "best_val": float("inf"), "history": [], "epochs": cfg.epochs}

    last = out / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]), opt.load_state_dict(ck["opt"])
        state = {**state, **ck["state"]}
        torch.set_rng_state(ck["rng"])
        log(f"resumed from epoch {state['epoch']} step {state['step']}  best val {state['best_val']:.4g}")
    elif init_from:
        ck = torch.load(init_from, map_location=device, weights_only=False)
        if ck["cfg"]["model"] != cfg.model or ck["cfg"]["model_kw"] != cfg.model_kw:
            raise ValueError(f"{init_from} is a {ck['cfg']['model']} {ck['cfg']['model_kw']}, "
                             f"not a {cfg.model} {cfg.model_kw}")
        model.load_state_dict(ck["model"])
        st = ck.get("state", {})
        log(f"initialized weights from {init_from} (trained {ck.get('epochs_trained', st.get('epoch', '?'))} epochs, "
            f"val relL2 {ck.get('best_val_rel_l2', st.get('best_val', float('nan'))):.4g}); optimizer starts fresh")
    # a budget-fitted epoch count from an earlier session is kept, unless the command asks for fewer
    epochs = min(cfg.epochs, state["epochs"]) if cfg.fit_to_budget else cfg.epochs
    state["epochs"] = epochs
    log(f"{cfg.model}: {count_params(model) / 1e6:.2f} M parameters, {steps_per_epoch} steps/epoch, "
        f"{epochs} epochs" + (f", budget {cfg.max_hours} h" if cfg.max_hours else ""))

    def lr_at(step):
        """Linear warm-up (5%) then cosine to 1% of cfg.lr, over the current
        number of epochs (which a resumed or budget-fitted run may change)."""
        total_steps = state["epochs"] * steps_per_epoch
        w = max(1, int(0.05 * total_steps))
        if step < w:
            return cfg.lr * (step + 1) / w
        t = min(1.0, (step - w) / max(1, total_steps - w))
        return cfg.lr * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * t)))

    use_amp = cfg.amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    pin = device.type == "cuda"
    qt, pvt, yt = (torch.from_numpy(a) for a in (tr.q, tr.pv, tr.y))

    def checkpoint(path):
        _save({"model": model.state_dict(), "opt": opt.state_dict(),
               "state": state, "rng": torch.get_rng_state(), "cfg": asdict(cfg)}, path)

    if not last.exists():
        checkpoint(last)             # proves the output folder is writable before any real work
        log(f"wrote {last}")

    t_ck = t_log = time.time()
    while state["epoch"] < state["epochs"]:
        ep = state["epoch"]
        model.train()
        g = torch.Generator().manual_seed(cfg.seed * 100003 + ep)
        perm = torch.randperm(len(tr), generator=g)
        done_in_epoch = state["step"] - ep * steps_per_epoch     # resume mid-epoch
        tot, nb, t0 = 0.0, 0, time.time()
        for bi in range(done_in_epoch, steps_per_epoch):
            idx = perm[bi * cfg.batch:(bi + 1) * cfg.batch]
            qb, pb, yb = qt[idx], pvt[idx], yt[idx]
            if pin:
                qb, pb, yb = qb.pin_memory(), pb.pin_memory(), yb.pin_memory()
            qb, pb, yb = (t.to(device, non_blocking=True) for t in (qb, pb, yb))
            xb = build_inputs(qb, pb)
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
            now = time.time()
            if now - t_log > cfg.log_seconds:
                rate = nb / (now - t0)
                log(f"  epoch {ep + 1} step {bi + 1}/{steps_per_epoch}  loss {tot / nb:.4f}  "
                    f"{rate:.1f} it/s  epoch ETA {_fmt_s((steps_per_epoch - bi - 1) / rate)}")
                t_log = now
            if now - t_ck > cfg.ckpt_minutes * 60:
                checkpoint(last)
                t_ck = now
            if cfg.max_hours and now - t_start > cfg.max_hours * 3600:
                checkpoint(last)
                log("time budget reached; checkpoint saved, rerun to resume")
                return state
        vm = evaluate(model, va, device)
        state["epoch"] += 1
        rec = {"epoch": state["epoch"], "train_rel_l2": tot / max(nb, 1), "val": vm,
               "lr": opt.param_groups[0]["lr"], "epoch_s": time.time() - t0}
        state["history"].append(rec)
        if cfg.fit_to_budget and cfg.max_hours and nb == steps_per_epoch:
            left = cfg.max_hours * 3600 * 0.95 - (time.time() - t_start)
            fit = max(state["epoch"], state["epoch"] + int(left // rec["epoch_s"]))
            if fit < state["epochs"]:
                log(f"fitting to the {cfg.max_hours} h budget: {state['epochs']} -> {fit} epochs")
                state["epochs"] = fit
        if vm["rel_l2_mean"] < state["best_val"]:
            state["best_val"] = vm["rel_l2_mean"]
            checkpoint(out / "best.pt")
        checkpoint(last)
        t_ck = time.time()
        (out / "history.json").write_text(json.dumps(state["history"], indent=1))
        left = (state["epochs"] - state["epoch"]) * rec["epoch_s"]
        log(f"epoch {state['epoch']:3d}/{state['epochs']}  train relL2 {rec['train_rel_l2']:.4f}  "
            f"val relL2 {vm['rel_l2_mean']:.4f}  peak err {vm['peak_err_K_mean']:.3f} K  "
            f"MAE {vm['mae_K']:.3f} K  ({rec['epoch_s']:.0f}s, ~{_fmt_s(left)} left)")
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

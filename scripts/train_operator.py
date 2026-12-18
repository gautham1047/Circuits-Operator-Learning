"""Train a thermal operator (FNO or U-Net) with checkpoint/resume, then
evaluate in kelvin on held-out test sets and benchmark its speed.

    python scripts/train_operator.py --train data/pkg_a data/real_train --out runs/fno \
        --test synthetic=data/pkg_test --test real_heldout=data/real_test --model fno --epochs 100

Rerunning the same command resumes from runs/fno/last.pt.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from thermal_op.train import TrainConfig, benchmark, evaluate, load_arrays, load_model, train  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", nargs="+", required=True, help="dataset directories to train on")
    ap.add_argument("--test", action="append", default=[], help="name=dir[,dir...] held-out test set")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="fno", choices=["fno", "unet"])
    ap.add_argument("--width", type=int, default=None, help="FNO width")
    ap.add_argument("--modes", type=int, default=None, help="FNO Fourier modes")
    ap.add_argument("--base", type=int, default=None, help="U-Net base channels")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    kw = {k: v for k, v in {"width": a.width, "modes": a.modes, "base": a.base}.items() if v is not None}
    cfg = TrainConfig(model=a.model, model_kw=kw, epochs=a.epochs, batch=a.batch, lr=a.lr, max_hours=a.max_hours)
    state = train(cfg, a.train, a.out, device=a.device)
    if state["epoch"] < cfg.epochs:
        return
    model, _ = load_model(Path(a.out) / "best.pt", a.device or "cpu")
    import torch
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev)
    results = {"best_val_rel_l2": state["best_val"], "test": {}, "speed": [benchmark(model, device=dev),
                                                                         benchmark(model, batch=32, device=dev)]}
    for t in a.test:
        name, dirs = t.split("=", 1)
        results["test"][name] = evaluate(model, load_arrays(dirs.split(",")), dev)
        print(name, json.dumps(results["test"][name], indent=1))
    print("speed", json.dumps(results["speed"], indent=1))
    (Path(a.out) / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

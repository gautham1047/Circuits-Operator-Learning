"""Train a thermal operator (FNO or U-Net) with checkpoint/resume, then
evaluate in kelvin on held-out test sets and benchmark its speed.

    python scripts/train_operator.py --train data/pkg_a data/real_train --out runs/fno \
        --test synthetic=data/pkg_test --test real_heldout=data/real_test --model fno --epochs 100

Rerunning the same command resumes from runs/fno/last.pt. Progress is printed
(flushed) and also appended to <out>/train.log.

Quick end-to-end test that finishes in about 2 hours, results.json included:

    python -u scripts/train_operator.py ... --out runs/fno_test2h --max-hours 2 --fit-to-budget --eval-partial
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from thermal_op.train import (TrainConfig, benchmark, evaluate, evaluate_gradients, file_logger,  # noqa: E402
                              load_arrays,
                              load_model, train)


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
    ap.add_argument("--ckpt-minutes", type=float, default=5.0, help="checkpoint last.pt at least this often")
    ap.add_argument("--fit-to-budget", action="store_true",
                    help="after epoch 1, cut --epochs so training (with a full LR decay) fits in --max-hours")
    ap.add_argument("--eval-partial", action="store_true",
                    help="evaluate best.pt and write results.json even if the time budget stopped training early")
    ap.add_argument("--grad-weight", type=float, default=0.0,
                    help="weight of the adjoint-gradient loss; needs gradients in the data (scripts/add_gradients.py)")
    ap.add_argument("--init-from", default=None,
                    help="weights (e.g. models/fno/model.pt) to start a new run from; ignored when <out>/last.pt exists")
    a = ap.parse_args()

    kw = {k: v for k, v in {"width": a.width, "modes": a.modes, "base": a.base}.items() if v is not None}
    cfg = TrainConfig(model=a.model, model_kw=kw, epochs=a.epochs, batch=a.batch, lr=a.lr, max_hours=a.max_hours,
                      ckpt_minutes=a.ckpt_minutes, fit_to_budget=a.fit_to_budget,
                      grad_weight=a.grad_weight)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    log = file_logger(Path(a.out) / "train.log")
    log(f"command: {' '.join(sys.argv)}")
    state = train(cfg, a.train, a.out, device=a.device, log=log, init_from=a.init_from)
    if state["epoch"] < state["epochs"] and not a.eval_partial:
        log(f"stopped at epoch {state['epoch']}/{state['epochs']}; rerun the same command to resume")
        return
    if not (Path(a.out) / "best.pt").exists():
        log("no best.pt yet (no epoch finished); nothing to evaluate")
        return
    log("evaluating best.pt on the test sets")
    model, _ = load_model(Path(a.out) / "best.pt", a.device or "cpu")
    import torch
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev)
    results = {"best_val_rel_l2": state["best_val"], "test": {}, "speed": [benchmark(model, device=dev),
                                                                         benchmark(model, batch=32, device=dev)]}
    for t in a.test:
        name, dirs = t.split("=", 1)
        ta = load_arrays(dirs.split(","))
        results["test"][name] = {**evaluate(model, ta, dev), **evaluate_gradients(model, ta, dev)}
        log(f"{name} {json.dumps(results['test'][name], indent=1)}")
    log(f"speed {json.dumps(results['speed'], indent=1)}")
    results["epochs_trained"], results["epochs_planned"] = state["epoch"], state["epochs"]
    (Path(a.out) / "results.json").write_text(json.dumps(results, indent=2))
    log(f"wrote {Path(a.out) / 'results.json'}")


if __name__ == "__main__":
    main()

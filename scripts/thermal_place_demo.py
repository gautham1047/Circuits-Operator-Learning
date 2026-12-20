"""Thermal-aware block placement on a GPU-like, industry-size die.

Places a 25 mm, ~400 W design (compute tiles, L2 slices, front end, fixed edge
PHYs) three ways and checks every result with the exact solver:

    1. wirelength + overlap only, then legalized
    2. (1) + thermal swap refinement scored by the exact solver
    3. (1) + thermal swap refinement scored by the FNO operator

    python scripts/thermal_place_demo.py --model models/fno/model.pt --save place.png
    python scripts/thermal_place_demo.py --model models/fno/model.pt --global-weight 20   # thermal term in global placement too
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from thermal_op.placement import (  # noqa: E402
    OperatorThermal, PowerRaster, SolverThermal, gpu_design, hpwl, place, power_map, swap_refine,
)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None, help="trained operator (model.pt); omit to run the solver only")
    ap.add_argument("--side-mm", type=float, default=25.0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--iters", type=int, default=600)
    ap.add_argument("--global-weight", type=float, default=0.0,
                    help="thermal weight in global placement (solver backend); 0 = wirelength only")
    ap.add_argument("--alpha", type=float, default=10.0, help="swap trade-off, K per metre of HPWL")
    ap.add_argument("--rounds", type=int, default=40)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--save", default=None, help="figure path (png)")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    d = gpu_design(side=a.side_mm * 1e-3)
    ex = SolverThermal(d.params)
    backends = [ex] + ([OperatorThermal.load(a.model, d.params, a.device)] if a.model else [])
    R = PowerRaster(d.side)
    theta = lambda x, y: ex(power_map(d, torch.tensor(x), torch.tensor(y), R)).detach().numpy()
    print(f"design: {d.k} blocks, {d.power.sum():.0f} W on {a.side_mm:.0f} mm; package "
          + ", ".join(f"{k}={v:.3g}" for k, v in d.params.items()))
    rows, keep = [], {}
    for seed in a.seeds:
        r = place(d, ex if a.global_weight else None, a.global_weight, iters=a.iters, exact=ex, seed=seed)
        rows.append({"seed": seed, "flow": "global" + (" + thermal" if a.global_weight else ""),
                     "hpwl_mm": r.hpwl * 1e3, "peak_K": r.peak_K, "seconds": r.seconds})
        keep[(seed, "global")] = (r.x, r.y)
        for be in backends:
            t = time.perf_counter()
            x, y, log = swap_refine(d, r.x, r.y, be, alpha_k_per_m=a.alpha, max_rounds=a.rounds)
            dt = time.perf_counter() - t
            rows.append({"seed": seed, "flow": f"+ swaps ({be.name})", "hpwl_mm": hpwl(x, y, d.nets, d.net_weight) * 1e3,
                         "peak_K": float(theta(x, y).max()), "seconds": dt, "swaps": len(log)})
            keep[(seed, be.name)] = (x, y)
        for row in rows[-1 - len(backends):]:
            print(f"seed {row['seed']}  {row['flow']:22s} HPWL {row['hpwl_mm']:7.1f} mm  peak (exact) {row['peak_K']:6.2f} K"
                  f"  {row['seconds']:6.1f} s" + (f"  {row['swaps']} swaps" if "swaps" in row else ""), flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1))
    if a.save:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
        seed = a.seeds[0]
        cols = [k for k in keep if k[0] == seed]
        fig, ax = plt.subplots(2, len(cols), figsize=(5 * len(cols), 9.5), squeeze=False)
        S = d.side * 1e3
        th_all = [theta(*keep[k]) for k in cols]
        vmin, vmax = min(t.min() for t in th_all), max(t.max() for t in th_all)
        for c, (k, th) in enumerate(zip(cols, th_all)):
            x, y = keep[k]
            q = power_map(d, torch.tensor(x), torch.tensor(y), R).numpy() / 1e4
            ax[0, c].imshow(q, origin="lower", extent=[0, S, 0, S], cmap="magma")
            for i in range(d.k):
                ec = "w" if d.names[i].startswith("sm") else ("c" if d.names[i].startswith("l2") else "0.6")
                ax[0, c].add_patch(Rectangle(((x[i] - d.w[i] / 2) * 1e3, (y[i] - d.h[i] / 2) * 1e3),
                                             d.w[i] * 1e3, d.h[i] * 1e3, fill=False, ec=ec, lw=0.7))
            name = {"global": "wirelength only", "solver": "+ swaps (exact solver)",
                    "operator": "+ swaps (FNO operator)"}[k[1]]
            ax[0, c].set_title(f"{name}\nHPWL {hpwl(x, y, d.nets, d.net_weight) * 1e3:.0f} mm  (power, W/cm²)")
            im = ax[1, c].imshow(th, origin="lower", extent=[0, S, 0, S], vmin=vmin, vmax=vmax)
            ax[1, c].set_title(f"temperature rise, peak {th.max():.1f} K")
            plt.colorbar(im, ax=ax[1, c], fraction=0.046)
        for axx in ax.ravel():
            axx.set_xlabel("mm")
        plt.tight_layout()
        plt.savefig(a.save, dpi=110)
        print("saved", a.save)


if __name__ == "__main__":
    main()

"""Run DREAMPlace with (or without) the thermal term and check the result with
the exact solver.

The benchmark is mapped onto a physical die --side-mm wide with --total-w of
synthetic power (thermal_op.dreamplace_thermal.synthetic_power), on a lidded
large-die package. Run it twice, --ratio 0 (baseline) and --ratio > 0, and
compare HPWL and the exact peak temperature in the two results.json files.

    python scripts/dreamplace_thermal.py --dreamplace ~/DREAMPlace/install \\
        --config ~/DREAMPlace/install/test/ispd2005/adaptec1.json \\
        --aux benchmarks/ispd2005/adaptec1/adaptec1.aux --out runs/dp/adaptec1_base --ratio 0
    python scripts/dreamplace_thermal.py ... --out runs/dp/adaptec1_fno --ratio 0.05 --model models/fno/model.pt
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from thermal_op.dreamplace_thermal import (  # noqa: E402
    ThermalInflation, ThermalTerm, disable, disable_inflation, enable, enable_inflation, exact_peak, power_from_csv, synthetic_power,
)
from thermal_op.placement import KernelThermal, OperatorThermal, PowerBlur, SolverThermal  # noqa: E402

# A lidded large-die package: 400 um die, 30 um solder TIM, 3 mm Cu lid, 6 mm Cu
# base, liquid cold plate. Scaled to --side-mm with the same ratios.
PACKAGE_25MM = dict(side=25e-3, t_die=400e-6, k_die=130.0, t_tim=30e-6, k_tim=8.0, t_spr=3e-3,
                    side_spr=45e-3, t_sink=6e-3, side_sink=90e-3, r_convec=0.03)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dreamplace", required=True, help="DREAMPlace install directory (has dreamplace/)")
    ap.add_argument("--config", required=True, help="DREAMPlace JSON config of the benchmark")
    ap.add_argument("--aux", default=None, help="override aux_input (bookshelf .aux)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--side-mm", type=float, default=25.0)
    ap.add_argument("--total-w", type=float, default=300.0)
    ap.add_argument("--power-csv", default=None,
                    help="per-instance power (scripts/orfs_power.tcl output) instead of synthetic power")
    ap.add_argument("--target-density", type=float, default=None, help="override target_density")
    ap.add_argument("--power-seed", type=int, default=0)
    ap.add_argument("--module-cells", type=int, default=4000, help="cells per synthetic module (one activity each)")
    ap.add_argument("--activity", type=float, nargs=2, default=(0.1, 4.0), help="module activity range, log-uniform")
    ap.add_argument("--ratio", type=float, default=0.05, help="thermal term / wirelength at switch-on; 0 = baseline")
    ap.add_argument("--start-iter", type=int, default=150)
    ap.add_argument("--every", type=int, default=5, help="full thermal evaluation every N objective calls")
    ap.add_argument("--model", default=None, help="FNO model.pt; omit for the exact-solver backend")
    ap.add_argument("--inflate", action="store_true",
                    help="thermal-driven density: inflate cells in hot regions (instead of / besides --ratio)")
    ap.add_argument("--inflate-map", choices=("thermal", "power"), default="thermal",
                    help="what drives inflation: the temperature map, or (control) power density alone")
    ap.add_argument("--blur-mm", type=float, default=0.0, help="Gaussian blur of the power map [mm] for --inflate-map power")
    ap.add_argument("--kernel", action="store_true", help="exact backend from a precomputed kernel instead of one solve per map")
    ap.add_argument("--refine", action="store_true", help="guide with the sublayered solver (closer to 3D, slower)")
    ap.add_argument("--inflate-percentile", type=float, default=50.0,
                    help="bins hotter than this percentile of the temperature map inflate")
    ap.add_argument("--inflate-exponent", type=float, default=2.0, help="inflation = (T / T_pct) ** exponent")
    ap.add_argument("--inflate-max", type=float, default=2.0, help="max area inflation per round")
    ap.add_argument("--inflate-rounds", type=int, default=3)
    ap.add_argument("--inflate-overflow", type=float, default=0.15, help="start inflating below this overflow")
    ap.add_argument("--iterations", type=int, default=None, help="override global placement iterations")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    a = ap.parse_args()
    if a.power_csv:
        a.power_csv = str(Path(a.power_csv).expanduser().resolve())   # before the chdir below

    dp = Path(a.dreamplace).expanduser().resolve()
    sys.path.insert(0, str(dp)), sys.path.insert(0, str(dp / "dreamplace"))
    os.chdir(dp)                                   # DREAMPlace resolves benchmark paths from its install dir
    import dreamplace.NonLinearPlace as NonLinearPlace
    import dreamplace.Params as Params
    import dreamplace.PlaceDB as PlaceDB

    params = Params.Params()
    params.load(a.config)
    if a.aux:
        params.aux_input = a.aux
    if a.target_density:
        params.target_density = a.target_density
    params.gpu, params.num_threads, params.plot_flag = a.gpu, a.threads, 0
    out = Path(a.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    params.result_dir = str(out)
    if a.iterations:
        for st in params.global_place_stages:
            st["iteration"] = a.iterations
    torch.set_num_threads(a.threads)
    np.random.seed(params.random_seed)

    t0 = time.time()
    placedb = PlaceDB.PlaceDB()
    placedb(params)
    side = a.side_mm * 1e-3
    r = side / PACKAGE_25MM["side"]
    pkg = {**PACKAGE_25MM, "side": side, "side_spr": PACKAGE_25MM["side_spr"] * r,
           "side_sink": PACKAGE_25MM["side_sink"] * r}
    if a.power_csv:
        power = power_from_csv(placedb, a.power_csv, a.total_w)
    else:
        power = synthetic_power(placedb, a.total_w, seed=a.power_seed, block=a.module_cells,
                                activity=tuple(a.activity))
    device = "cuda" if a.gpu else "cpu"
    if a.model:
        backend = OperatorThermal.load(a.model, pkg, device)
    else:
        backend = KernelThermal(pkg, device=device, refine=a.refine) if a.kernel else SolverThermal(pkg, refine=a.refine)
    term = ThermalTerm(placedb, power, side, backend, ratio=a.ratio, start_iter=a.start_iter, every=a.every)
    if a.ratio > 0:
        enable(term)
    infl = None
    if a.inflate:
        if a.inflate_map == "power":
            backend = PowerBlur(pkg, sigma=a.blur_mm * 1e-3)
        infl = ThermalInflation(placedb, power, side, backend, percentile=a.inflate_percentile)
        infl.configure(params)
        params.route_opt_adjust_exponent, params.max_route_opt_adjust_rate = a.inflate_exponent, a.inflate_max
        params.max_num_area_adjust, params.node_area_adjust_overflow = a.inflate_rounds, a.inflate_overflow
        enable_inflation(infl)
    placer = NonLinearPlace.NonLinearPlace(params, placedb, None)
    placer(params, placedb, params.global_place_stages[0]["learning_rate"])
    disable(), disable_inflation()
    pos = placer.pos[0].data.clone().cpu()
    hpwl = float(placer.op_collections.hpwl_op(placer.pos[0]).item())
    peak, theta = exact_peak(placedb, pos.numpy().astype(np.float64), power, side, pkg)
    res = {"design": params.design_name(), "ratio": a.ratio,
           "backend": backend.name if (a.ratio > 0 or a.inflate) else None,
           "inflate": vars(a) if a.inflate else None, "inflation_rounds": infl.rounds if infl else None,
           "hpwl": hpwl, "peak_K_exact": peak, "peak_K_exact_128": exact_peak(placedb, pos.numpy().astype(np.float64), power, side, pkg, n=128)[0],
           "peak_K_refined": exact_peak(placedb, pos.numpy().astype(np.float64), power, side, pkg, refine=True)[0],
           "mean_K": float(theta.mean()), "seconds": time.time() - t0,
           "total_w": a.total_w, "power_csv": a.power_csv,
           "target_density": float(params.target_density), "side_mm": a.side_mm, "package": pkg, "lambda_T": term.lam,
           "thermal_calls": term.calls, "history": term.history}
    (out / "results.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(out / "result.npz", pos=pos.numpy(), theta=theta, power=power)
    print(f"{res['design']}: HPWL {hpwl:.4e}  exact peak {peak:.2f} K  ({res['seconds']:.0f} s)  -> {out}")


if __name__ == "__main__":
    main()

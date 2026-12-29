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
from thermal_op.charge_density import ARMS, ChargeField, charge_map, disable_charge, enable_charge  # noqa: E402
from thermal_op.cooling import CASES, LocalThermal, with_cooling  # noqa: E402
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
    ap.add_argument("--place-seed", type=int, default=None, help="override DREAMPlace's random_seed (starting noise, fillers)")
    ap.add_argument("--module-cells", type=int, default=4000, help="cells per synthetic module (one activity each)")
    ap.add_argument("--activity", type=float, nargs=2, default=(0.1, 4.0), help="module activity range, log-uniform")
    ap.add_argument("--ratio", type=float, default=0.05, help="thermal term / wirelength at switch-on; 0 = baseline")
    ap.add_argument("--start-iter", type=int, default=150)
    ap.add_argument("--every", type=int, default=5, help="full thermal evaluation every N objective calls")
    ap.add_argument("--model", default=None, help="FNO model.pt; omit for the exact-solver backend")
    ap.add_argument("--inflate", action="store_true",
                    help="thermal-driven density: inflate cells in hot regions (instead of / besides --ratio)")
    ap.add_argument("--inflate-map", choices=("thermal", "power", "local"), default="thermal",
                    help="what drives inflation: the temperature map, or a control: power density alone, or "
                         "power density times local cooling resistance (no lateral heat flow)")
    ap.add_argument("--cooling", choices=tuple(CASES), default="reference", help="package and cooling case (thermal_op.cooling)")
    ap.add_argument("--blur-mm", type=float, default=0.0, help="Gaussian blur of the power map [mm] for --inflate-map power")
    ap.add_argument("--kernel", action="store_true", help="exact backend from a precomputed kernel instead of one solve per map")
    ap.add_argument("--refine", action="store_true", help="guide with the sublayered solver (closer to 3D, slower)")
    ap.add_argument("--inflate-percentile", type=float, default=50.0,
                    help="bins hotter than this percentile of the temperature map inflate")
    ap.add_argument("--inflate-exponent", type=float, default=2.0, help="inflation = (T / T_pct) ** exponent")
    ap.add_argument("--inflate-max", type=float, default=2.0, help="max area inflation per round")
    ap.add_argument("--inflate-rounds", type=int, default=3)
    ap.add_argument("--inflate-overflow", type=float, default=0.15, help="start inflating below this overflow")
    ap.add_argument("--arm", choices=ARMS, default="density",
                    help="what the spreading term acts on (thermal_op.charge_density); density = stock DREAMPlace")
    ap.add_argument("--whitespace", type=float, default=0.8, help="mixed / waterfill: share of free area given to hot cells")
    ap.add_argument("--mu", type=float, default=1.0, help="density+heat: weight of the heat energy relative to density")
    ap.add_argument("--heat-grid", type=int, default=64, help="grid of the heat arms (the FNO needs 64)")
    ap.add_argument("--macros", choices=("blocked", "power"), default="blocked",
                    help="fixed macros in the power / heat arms: a full charge, or only their own power")
    ap.add_argument("--macro-rel", type=float, default=0.15, help="synthetic macro power density / mean cell power density")
    ap.add_argument("--iterations", type=int, default=None, help="global placement iteration limit (default: the config's, or 3000 with --inflate)")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    a = ap.parse_args()
    if a.inflate and a.arm != "density":
        ap.error("--inflate works with --arm density only")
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
    if a.place_seed is not None:
        params.random_seed = a.place_seed
    params.gpu, params.num_threads, params.plot_flag = a.gpu, a.threads, 0
    out = Path(a.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    params.result_dir = str(out)
    if a.inflate and not a.iterations:
        a.iterations = 3000                        # each round re-spreads the cells; DREAMPlace's 1000 stops mid-round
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
    pkg = with_cooling(pkg, a.cooling)
    if a.model and a.cooling not in ("reference", "lidless"):
        ap.error("the operator does not model uneven cooling")
    if a.power_csv:
        power = power_from_csv(placedb, a.power_csv, a.total_w)
    else:
        power = synthetic_power(placedb, a.total_w, seed=a.power_seed, block=a.module_cells,
                                activity=tuple(a.activity), macro_rel=a.macro_rel)
    device = "cuda" if a.gpu else "cpu"
    if a.model:
        backend = OperatorThermal.load(a.model, pkg, device)
    else:
        backend = KernelThermal(pkg, a.heat_grid, device=device, refine=a.refine) if a.kernel else SolverThermal(pkg, a.heat_grid, refine=a.refine)
    term = ThermalTerm(placedb, power, side, backend, ratio=a.ratio, start_iter=a.start_iter, every=a.every)
    if a.ratio > 0:
        enable(term)
    infl = None
    if a.inflate:
        if a.inflate_map == "power":
            backend = PowerBlur(pkg, sigma=a.blur_mm * 1e-3)
        elif a.inflate_map == "local":
            backend = LocalThermal(pkg)
        infl = ThermalInflation(placedb, power, side, backend, percentile=a.inflate_percentile)
        infl.configure(params)
        params.route_opt_adjust_exponent, params.max_route_opt_adjust_rate = a.inflate_exponent, a.inflate_max
        params.max_num_area_adjust, params.node_area_adjust_overflow = a.inflate_rounds, a.inflate_overflow
        enable_inflation(infl)
    placedb._target_density = float(params.target_density)
    field = ChargeField(placedb, power, a.arm, backend=backend, package=pkg, n=a.heat_grid,
                        whitespace=a.whitespace, mu=a.mu, macros=a.macros)
    enable_charge(field)
    placer = NonLinearPlace.NonLinearPlace(params, placedb, None)
    gp = {}
    legalize = placer.op_collections.legalize_op

    def legalize_and_record(pos):
        """Global-placement quality before legalization, and how far legalization moves cells."""
        nm, nn = placedb.num_movable_nodes, placedb.num_nodes
        t1 = time.time()
        before = pos.data.clone()
        after = legalize(pos)
        d = (after.data - before).abs()
        dist = d[:nm] + d[nn:nn + nm]
        field.area_overflow.reset()                          # cell inflation is undone by now
        of, _ = field.area_overflow(before)
        cells = charge_map(field.area_overflow, before, fillers=False)
        k = cells.shape[0] // 64
        coarse = cells.reshape(64, k, 64, k).mean((1, 3))
        gp.update(hpwl=float(placer.op_collections.hpwl_op(before)), hpwl_legal=float(placer.op_collections.hpwl_op(after)),
                  area_overflow=float(of / placedb.total_movable_node_area), max_density_64=float(coarse.max()),
                  legal_disp_mean_rows=float(dist.mean() / placedb.row_height),
                  legal_disp_p95_rows=float(dist.double().quantile(0.95) / placedb.row_height),
                  peak_K=exact_peak(placedb, before.double().numpy(), power, side, pkg)[0],
                  gp_seconds=t1 - t0, legal_seconds=time.time() - t1)
        gp["pos"] = before.numpy()
        return after

    placer.op_collections.legalize_op = legalize_and_record
    metrics = placer(params, placedb, params.global_place_stages[0]["learning_rate"])
    disable(), disable_inflation(), disable_charge()
    gp_pos = gp.pop("pos", None)
    flat = [m for x in metrics[:-2] for y in x for m in y] if isinstance(metrics[0], list) else []
    gp["iterations"] = len(flat)
    trace = [{"hpwl": float(m.hpwl), "charge_overflow": float(m.overflow)} for m in flat[::10]]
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
           "thermal_calls": term.calls, "arm": a.arm,
           "args": vars(a), "gp": gp, "trace": trace, "history": term.history}
    (out / "results.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(out / "result.npz", pos=pos.numpy(), theta=theta, power=power, gp_pos=gp_pos)
    if gp.get("hpwl", 0) > 1.1 * hpwl or (trace and trace[-1]["charge_overflow"] > 0.15):
        print("WARNING: global placement did not converge (overflow or wirelength still high); discard this run")
    print(f"{res['design']} [{a.arm}]: GP area overflow {gp.get('area_overflow', float('nan')):.3f}  HPWL {hpwl:.4e}  exact peak {peak:.2f} K  ({res['seconds']:.0f} s)  -> {out}")


if __name__ == "__main__":
    main()

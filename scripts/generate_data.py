"""Generate a thermal-operator dataset.

Default model is the multi-layer package (die -> TIM -> spreader -> sink),
validated against HotSpot; --n counts packages, each solved with
--maps-per-package power maps against one factorization.

Examples (from the repo root, venv active):
    python scripts/generate_data.py --out data/pkg_smoke --n 8 --res 32
    python scripts/generate_data.py --out data/pkg_64 --n 1000 --maps-per-package 8 --res 64
    python scripts/generate_data.py --out data/real_64 --n 500 --maps-per-package 4 --source data/orfs_maps

Industry-size dies (8 to 32 mm GPU / CPU / accelerator floorplans, large-die packages):
    python scripts/generate_data.py --out data/soc_64 --n 4000 --maps-per-package 10 --family soc --package large

Legacy single-sheet (h-map) model:
    python scripts/generate_data.py --model sheet --out data/smoke --n 64 --res 32
    python scripts/generate_data.py --out data/v0_64 --n 5000 --res 64 --refine 4
    python scripts/generate_data.py --out data/v0_cells --n 2000 --family cells --notch-prob 0.2
"""

import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from thermal_op.dataset import write_dataset  # noqa: E402
from thermal_op.layouts import GeneratorConfig  # noqa: E402
from thermal_op.package import PACKAGE_PRESETS, write_package_dataset  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output directory (must not already hold a dataset)")
    ap.add_argument("--model", default="stack", choices=["stack", "sheet"],
                    help="stack (multi-layer package, default) or sheet (legacy single-sheet h-map)")
    ap.add_argument("--n", type=int, default=1000, help="packages (stack) or samples (sheet)")
    ap.add_argument("--source", default=None,
                    help="stack only: directory of OpenROAD dumps (openroad/dump_power.tcl) to compose "
                         "real-design dies from; default is synthetic power maps")
    ap.add_argument("--maps-per-package", type=int, default=8, help="stack only: power maps per package")
    ap.add_argument("--res", type=int, default=64, help="grid resolution N (inputs and outputs are N x N)")
    ap.add_argument("--refine", type=int, default=4,
                    help="solver sub-cells per grid cell, per axis (4 resolves 1-cell oxide trenches to ~1%%)")
    ap.add_argument("--side-mm", type=float, nargs=2, default=None, metavar=("MIN", "MAX"),
                    help="stack only: die side range in mm, log-uniform (default 2 20)")
    ap.add_argument("--family", default="random", choices=["random", "floorplan", "cells", "mixed", "soc"],
                    help="soc: industry-scale floorplans (stack only; real blocks from --source texture the tiles)")
    ap.add_argument("--package", default="default", choices=sorted(PACKAGE_PRESETS),
                    help="stack only: package parameter ranges (large: 8-32 mm dies, lids, liquid cooling)")
    ap.add_argument("--sublayers", action="store_true",
                    help="stack only: label with the sublayered solver (closer to 3D, about 5x slower)")
    ap.add_argument("--notch-prob", type=float, default=0.0, help="chance of a non-rectangular die")
    ap.add_argument("--seed", type=int, default=0, help="first seed; sample i uses seed+i")
    ap.add_argument("--workers", type=int, default=None, help="processes (default: CPU count - 1)")
    ap.add_argument("--shard-size", type=int, default=256)
    ap.add_argument("--method", default="direct", choices=["direct", "cg_amg"],
                    help="linear solver; cg_amg needs pyamg and helps for res >= 256")
    ap.add_argument("--scheme", default="fvm", choices=["fvm", "fem"],
                    help="fvm (default, fast) or fem (scikit-fem cross-check)")
    a = ap.parse_args()

    cfg = GeneratorConfig(resolution=a.res, family=a.family, notch_prob=a.notch_prob)
    if a.model == "stack":
        print(f"Generating {a.n} packages x {a.maps_per_package} maps at {a.res}x{a.res} -> {a.out}")
        pcfg = PACKAGE_PRESETS[a.package]
        if a.side_mm:
            pcfg = replace(pcfg, side_mm=tuple(a.side_mm))
        out = write_package_dataset(a.out, a.n, a.maps_per_package, pcfg=pcfg, gcfg=cfg, seed=a.seed,
                                    workers=a.workers, shard_size=a.shard_size, source=a.source, sublayers=a.sublayers)
        print(f"Done: {out}")
        return
    print(f"Generating {a.n} samples at {a.res}x{a.res} (refine {a.refine}) -> {a.out}")
    out = write_dataset(a.out, a.n, cfg, seed=a.seed, refine=a.refine, method=a.method, scheme=a.scheme,
                        workers=a.workers, shard_size=a.shard_size)
    print(f"Done: {out}")


if __name__ == "__main__":
    main()

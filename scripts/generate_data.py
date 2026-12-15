"""Generate a thermal-operator dataset.

Examples (from the repo root, venv active):
    python scripts/generate_data.py --out data/smoke --n 64 --res 32
    python scripts/generate_data.py --out data/v0_64 --n 5000 --res 64 --refine 4
    python scripts/generate_data.py --out data/v0_cells --n 2000 --family cells --notch-prob 0.2
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from thermal_op.dataset import write_dataset  # noqa: E402
from thermal_op.layouts import GeneratorConfig  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output directory (must not already hold a dataset)")
    ap.add_argument("--n", type=int, default=1000, help="number of samples")
    ap.add_argument("--res", type=int, default=64, help="grid resolution N (inputs and outputs are N x N)")
    ap.add_argument("--refine", type=int, default=4,
                    help="solver sub-cells per grid cell, per axis (4 resolves 1-cell oxide trenches to ~1%%)")
    ap.add_argument("--family", default="random", choices=["random", "floorplan", "cells", "mixed"])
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
    print(f"Generating {a.n} samples at {a.res}x{a.res} (refine {a.refine}) -> {a.out}")
    out = write_dataset(a.out, a.n, cfg, seed=a.seed, refine=a.refine, method=a.method, scheme=a.scheme,
                        workers=a.workers, shard_size=a.shard_size)
    print(f"Done: {out}")


if __name__ == "__main__":
    main()

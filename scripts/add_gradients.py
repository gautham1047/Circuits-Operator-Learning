"""Add exact adjoint-gradient targets to package datasets (for --grad-weight).

    python scripts/add_gradients.py data/pkg_64 data/pkg_test --beta 2.0

Writes grad_<shard>.npz and gradients.json next to each dataset's shards; one
factorization per package, two back-substitutions per sample. Rerunning skips
shards that are already done, so it is safe to interrupt.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from thermal_op.gradients import write_gradients  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+", help="dataset directories")
    ap.add_argument("--beta", type=float, default=2.0, help="smooth-peak sharpness, 1/K (placement objective)")
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    for d in a.dirs:
        print(f"{d}:", flush=True)
        write_gradients(d, beta=a.beta, workers=a.workers, log=lambda m: print(m, flush=True))
        print(f"done: {d}", flush=True)


if __name__ == "__main__":
    main()

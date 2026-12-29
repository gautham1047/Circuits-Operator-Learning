"""Re-solve package datasets with the sublayered solver, keeping their power maps.

    python scripts/relabel_data.py data/soc_train data/soc_train_sub [--gradients]

The single-node-per-layer solver that labelled the first datasets over-spreads heat
(thermal_op.stack.refine_stack). Interrupted runs resume where they stopped.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from thermal_op.package import relabel_dataset  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--gradients", action="store_true", help="also compute the exact gradient targets")
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    log = lambda m: print(m, flush=True)  # noqa: E731
    relabel_dataset(a.src, a.dst, beta=a.beta if a.gradients else None, workers=a.workers, log=log)
    print(f"done: {a.dst}")


if __name__ == "__main__":
    main()

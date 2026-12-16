"""Plot power maps and die temperature for samples of a package dataset.

    python scripts/visualize_package.py data/pkg_64 --n 4 --save pkg_samples.png
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from thermal_op.package import load_package_raw, package_problem_at  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--save", default=None)
    a = ap.parse_args()
    raw = load_package_raw(a.data)
    idx = np.linspace(0, len(raw["q"]) - 1, a.n).astype(int)
    fig, ax = plt.subplots(2, a.n, figsize=(3.4 * a.n, 6.4), squeeze=False)
    for c, i in enumerate(idx):
        p = package_problem_at(raw, i)
        mm = p.side * 1e3
        ext = (0, mm, 0, mm)
        im = ax[0, c].imshow(p.q / 1e4, origin="lower", extent=ext, cmap="magma")
        fig.colorbar(im, ax=ax[0, c], shrink=0.8, label="W/cm$^2$")
        ax[0, c].set_title(f"#{i}: {mm:.1f} mm die, {p.total_power():.1f} W\n"
                           f"TIM k={p.params['k_tim']:.1f}, R_conv={p.params['r_convec']:.2f} K/W",
                           fontsize=9)
        im = ax[1, c].imshow(raw["theta"][i], origin="lower", extent=ext, cmap="inferno")
        fig.colorbar(im, ax=ax[1, c], shrink=0.8, label="rise (K)")
        ax[1, c].set_xlabel("mm")
    ax[0, 0].set_ylabel("power density")
    ax[1, 0].set_ylabel("temperature rise")
    fig.tight_layout()
    if a.save:
        fig.savefig(a.save, dpi=130)
    else:
        plt.show()


if __name__ == "__main__":
    main()

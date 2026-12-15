"""Plot a few samples of a generated dataset: power, conductivity, heat sink, temperature.

    python scripts/visualize_samples.py data/smoke --n 4 --save samples.png
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from thermal_op.dataset import load_raw  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--save", default=None, help="write a PNG instead of opening a window")
    a = ap.parse_args()

    raw = load_raw(a.data_dir)
    idx = range(a.start, min(a.start + a.n, len(raw["side"])))
    fig, axes = plt.subplots(len(idx), 4, figsize=(14, 3.3 * len(idx)), squeeze=False)
    for row, i in zip(axes, idx):
        m = raw["mask"][i]
        L = raw["side"][i] * 1e3
        ext = (0, L, 0, L)
        panels = [
            (raw["q"][i] / 1e4, "power density [W/cm$^2$]", "inferno"),
            (raw["k"][i], "conductivity k [W/m/K]", "viridis"),
            (raw["h"][i] / 1e4, "heat-sink h [W/cm$^2$/K]", "cividis"),
            (raw["theta"][i] + raw["T_amb"][i], "temperature [$^\\circ$C]", "magma"),
        ]
        for ax, (f, title, cmap) in zip(row, panels):
            im = ax.imshow(np.ma.masked_where(~m, f), origin="lower", extent=ext, cmap=cmap)
            ax.set_title(f"#{i}  {title}", fontsize=9)
            ax.set_xlabel("x [mm]", fontsize=8)
            fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    if a.save:
        fig.savefig(a.save, dpi=120)
        print(f"saved {a.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()

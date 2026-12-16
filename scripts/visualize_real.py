"""Real-design power maps: each placed block on its own, then composed dies
with their temperature from the stack model.

    python scripts/visualize_real.py data/orfs_maps --save real_maps.png
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from thermal_op.package import PackageProblem, hotspot_params, solve_package, with_die_side  # noqa: E402
from thermal_op.real_maps import block_map, compose_die, load_blocks  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("maps")
    ap.add_argument("--dies", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--save", default=None)
    a = ap.parse_args()
    blocks = load_blocks(a.maps)
    cols = max(6, a.dies)
    brows = -(-len(blocks) // cols)
    fig, ax = plt.subplots(brows + 2, cols, figsize=(3.0 * cols, 2.9 * (brows + 2)), squeeze=False)
    for axis in ax.ravel():
        axis.axis("off")
    for i, b in enumerate(blocks):
        axb = ax[i // cols, i % cols]
        q, side = block_map(b, 64)
        um = side * 1e6
        im = axb.imshow(q / 1e4, origin="lower", extent=(0, um, 0, um), cmap="magma")
        axb.axis("on")
        axb.set_title(f"{b.name.replace('_', ' ', 1)}\n{b.meta['n_instances']} cells, {b.width * 1e6:.0f} µm, "
                      f"{b.total_power * 1e3:.1f} mW", fontsize=8)
        fig.colorbar(im, ax=axb, shrink=0.7).ax.tick_params(labelsize=7)
        axb.tick_params(labelsize=7)
    rng = np.random.default_rng(a.seed)
    for c in range(a.dies):
        q, side, meta = compose_die(rng, blocks)
        p = PackageProblem(q=q, params=with_die_side(hotspot_params(), side))
        th = solve_package(p)
        mm = side * 1e3
        for r, (f, cm, lab) in enumerate([(q / 1e4, "magma", "W/cm²"), (th, "inferno", "K rise")], start=brows):
            im = ax[r, c].imshow(f, origin="lower", extent=(0, mm, 0, mm), cmap=cm)
            ax[r, c].axis("on")
            ax[r, c].tick_params(labelsize=7)
            fig.colorbar(im, ax=ax[r, c], shrink=0.7, label=lab).ax.tick_params(labelsize=7)
            for x0, y0, w, h in meta["rects_m"]:
                ax[r, c].add_patch(plt.Rectangle((x0 * 1e3, y0 * 1e3), w * 1e3, h * 1e3, fill=False,
                                                 ec="cyan", lw=0.4))
        ax[brows, c].set_title(f"composed die {mm:.2f} mm, {len(meta['blocks'])} blocks,\n"
                           f"{p.total_power():.2f} W", fontsize=8)
        ax[brows + 1, c].set_title(f"temperature (HotSpot package), peak {th.max():.2f} K", fontsize=8)
    fig.suptitle("Real placed designs (OpenROAD; µm axes, W/cm²), then dies composed from them (mm axes) with temperature",
                 fontsize=10)
    fig.tight_layout()
    if a.save:
        fig.savefig(a.save, dpi=130)
    else:
        plt.show()


if __name__ == "__main__":
    main()

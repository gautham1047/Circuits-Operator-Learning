"""Compare our multi-layer FVM model against HotSpot's grid model on the same
floorplan, power and package.

Run HotSpot first (Linux/WSL), e.g. for its example1 (EV6 floorplan):
    hotspot -c example.config -f ev6.flp -p avg.ptrace -materials_file example.materials \
            -model_type grid -grid_rows 64 -grid_cols 64 -grid_steady_file avg.grid.steady
then
    python scripts/compare_hotspot.py --flp ev6.flp --ptrace avg.ptrace \
            --grid-steady avg.grid.steady --n 64 --save hotspot_compare.png
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from thermal_op.fvm import solve_fvm  # noqa: E402
from thermal_op.representation import ThermalProblem  # noqa: E402
from thermal_op.stack import Stack, StackModel, series_h  # noqa: E402


def read_flp(path):
    """HotSpot .flp: name width height left bottom (metres)."""
    blocks = []
    for line in Path(path).read_text().splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        f = line.split()
        if len(f) >= 5:
            blocks.append((f[0], *map(float, f[1:5])))
    return blocks


def read_ptrace(path):
    """Header of block names, then rows of powers; returns the mean row."""
    lines = [l for l in Path(path).read_text().splitlines() if l.strip()]
    names = lines[0].split()
    vals = np.array([[float(x) for x in l.split()] for l in lines[1:]])
    return dict(zip(names, vals.mean(axis=0)))


def read_grid_steady(path, n, layer=0):
    """HotSpot grid steady file -> (n, n) kelvin, row 0 = bottom (our convention)."""
    out, cur = {}, None
    for line in Path(path).read_text().splitlines():
        if line.startswith("Layer"):
            cur = int(line.split()[1].rstrip(":"))
            out[cur] = []
        elif line.strip():
            out[cur].append(float(line.split()[1]))
    return np.array(out[layer]).reshape(n, n)[::-1]       # HotSpot row 0 is the top


def power_grid(blocks, power, n):
    """Spread each block's power over the n x n die grid by area overlap -> W per cell."""
    W = max(b[3] + b[1] for b in blocks)
    H = max(b[4] + b[2] for b in blocks)
    xe, ye = np.linspace(0, W, n + 1), np.linspace(0, H, n + 1)
    P = np.zeros((n, n))
    for name, w, h, x0, y0 in blocks:
        ox = np.clip(np.minimum(xe[1:], x0 + w) - np.maximum(xe[:-1], x0), 0, None)
        oy = np.clip(np.minimum(ye[1:], y0 + h) - np.maximum(ye[:-1], y0), 0, None)
        P += power.get(name, 0.0) / (w * h) * np.outer(oy, ox)
    return P, W, H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flp", required=True)
    ap.add_argument("--ptrace", required=True)
    ap.add_argument("--grid-steady", required=True)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--ambient", type=float, default=318.15)
    ap.add_argument("--save", default=None)
    a = ap.parse_args()

    blocks = read_flp(a.flp)
    P, W, H = power_grid(blocks, read_ptrace(a.ptrace), a.n)
    hs = read_grid_steady(a.grid_steady, a.n) - a.ambient

    stack = Stack.hotspot_default()
    model = StackModel(stack, W, H, a.n, a.n)
    ours = model.die_rise(P)

    # single-sheet compact model (what the first dataset generator used), with the
    # uniform h that best fits HotSpot: the most generous test of that simplification
    from scipy.optimize import minimize_scalar

    q = P / (W / a.n * H / a.n)

    def compact_for(log_h):
        prob = ThermalProblem(side=W, thickness=stack.layers[0].thickness, q=q,
                              k=np.full(q.shape, stack.layers[0].k), h=np.full(q.shape, 10 ** log_h))
        return solve_fvm(prob).theta

    best = minimize_scalar(lambda lh: np.linalg.norm(compact_for(lh) - hs), bounds=(3, 6.5), method="bounded")
    h1 = 10 ** best.x
    compact = compact_for(best.x)

    def report(name, t):
        err = t - hs
        print(f"{name:28s} peak {t.max():6.2f} K (HotSpot {hs.max():6.2f})   "
              f"max |err| {np.abs(err).max():5.2f} K   mean |err| {np.abs(err).mean():5.2f} K   "
              f"rel L2 {np.linalg.norm(err) / np.linalg.norm(hs):.3f}")

    print(f"die {W*1e3:.1f} x {H*1e3:.1f} mm, total power {P.sum():.2f} W, grid {a.n}x{a.n}, "
          f"{model.n} unknowns in the stack model")
    report("multi-layer FVM (ours)", ours)
    report(f"single sheet, best h={h1:.0f}", compact)
    print(f"(1D series h under the die would be {series_h(stack, W, H):.0f} W/m^2K)")

    if a.save:
        import matplotlib.pyplot as plt

        ext = (0, W * 1e3, 0, H * 1e3)
        vmin, vmax = min(hs.min(), ours.min()), max(hs.max(), ours.max())
        fig, ax = plt.subplots(1, 5, figsize=(24, 4.6))
        im = ax[0].imshow(P / (W / a.n * H / a.n) / 1e4, origin="lower", extent=ext, cmap="inferno")
        ax[0].set_title("power density [W/cm$^2$]")
        for nm, b in [(blocks[i][0], blocks[i]) for i in range(len(blocks))]:
            ax[0].add_patch(plt.Rectangle((b[3] * 1e3, b[4] * 1e3), b[1] * 1e3, b[2] * 1e3,
                                          fill=False, ec="w", lw=0.4))
        fig.colorbar(im, ax=ax[0], fraction=0.046)
        for i, (t, ttl) in enumerate([(hs, "HotSpot grid model: rise [K]"),
                                      (ours, "our multi-layer FVM: rise [K]")], start=1):
            im = ax[i].imshow(t, origin="lower", extent=ext, cmap="magma", vmin=vmin, vmax=vmax)
            ax[i].set_title(ttl)
            fig.colorbar(im, ax=ax[i], fraction=0.046)
        d = ours - hs
        lim = np.abs(d).max()
        im = ax[3].imshow(d, origin="lower", extent=ext, cmap="RdBu_r", vmin=-lim, vmax=lim)
        ax[3].set_title("ours - HotSpot [K]")
        fig.colorbar(im, ax=ax[3], fraction=0.046)
        ax[4].scatter(hs.ravel(), ours.ravel(), s=2, label="multi-layer FVM")
        ax[4].scatter(hs.ravel(), compact.ravel(), s=2, alpha=0.5, label="single sheet, best-fit h")
        lo, hi = hs.min(), max(hs.max(), compact.max())
        ax[4].plot([lo, hi], [lo, hi], "k--", lw=1)
        ax[4].set_xlabel("HotSpot rise [K]"), ax[4].set_ylabel("our rise [K]")
        ax[4].set_title("cell-by-cell parity"), ax[4].legend(fontsize=9)
        for x in ax[:4]:
            x.set_xlabel("x [mm]")
        fig.tight_layout()
        fig.savefig(a.save, dpi=110)
        print(f"saved {a.save}")


if __name__ == "__main__":
    main()

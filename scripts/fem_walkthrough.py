"""Visual walkthrough of the whole pipeline for ONE generated die:

  1. physical inputs (power q, conductivity k, heat sink h, die mask)
  2. FEM discretization (triangle mesh carrying k per element, system matrix)
  3. solve (nodal P1 temperature, cross-section through an oxide trench)
  4. what the network sees (4 input channels) and must predict (1 output channel)

    python scripts/fem_walkthrough.py --seed 0 --res 32 --refine 2 --save walkthrough.png
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.tri as mtri  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from thermal_op import GeneratorConfig, generate_problem, solve  # noqa: E402
from thermal_op.constants import DT_REF, G_REF  # noqa: E402
from thermal_op.representation import INPUT_CHANNELS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--res", type=int, default=32)
    ap.add_argument("--refine", type=int, default=2)
    ap.add_argument("--save", default="walkthrough.png")
    a = ap.parse_args()

    cfg = GeneratorConfig(resolution=a.res, family="mixed", notch_prob=1.0, trench_prob=1.0)
    p = generate_problem(np.random.default_rng(a.seed), cfg)
    sol = solve(p, refine=a.refine, scheme="fem", keep_fem=True)  # shows the FEM mesh
    fem = sol.info["fem"]
    mesh, u, A = fem["mesh"], fem["u"], fem["A"]
    Lmm = p.side * 1e3
    ext = (0, Lmm, 0, Lmm)
    X, Y = mesh.p * Lmm                                  # node coords in mm
    tri = mtri.Triangulation(X, Y, mesh.t.T)
    theta_nodes = u * DT_REF
    m = p.mask

    fig = plt.figure(figsize=(22, 21))
    gs = fig.add_gridspec(4, 5, hspace=0.42, wspace=0.32)

    def title_row(row, text):
        fig.text(0.075, 0.905 - row * 0.2055, text, fontsize=15, weight="bold", ha="left")

    def show(ax, f, title, cmap, norm=None, cbl=""):
        im = ax.imshow(np.ma.masked_where(~m, f), origin="lower", extent=ext, cmap=cmap, norm=norm,
                       interpolation="nearest")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("x [mm]")
        cb = fig.colorbar(im, ax=ax, fraction=0.046)
        cb.set_label(cbl)
        return im

    # ---------------- row 1: physical inputs
    title_row(0, f"1. Physical inputs  -  a {Lmm:.2f} mm die, {p.thickness*1e6:.0f} um thick, "
                 f"{p.total_power():.2f} W total,  grid {p.n}x{p.n}")
    show(fig.add_subplot(gs[0, 0]), p.q / 1e4, "power density q", "inferno", cbl="W/cm$^2$")
    show(fig.add_subplot(gs[0, 1]), p.k, "conductivity k (materials)", "viridis", LogNorm(), "W/(m K)")
    show(fig.add_subplot(gs[0, 2]), p.h / 1e4, "heat-sink coupling h", "cividis", cbl="W/(cm$^2$ K)")
    ax = fig.add_subplot(gs[0, 3])
    ax.imshow(m, origin="lower", extent=ext, cmap="Greys_r", vmin=-0.3, vmax=1)
    ax.set_title("die mask (white = die)", fontsize=11)
    ax.set_xlabel("x [mm]")
    ax = fig.add_subplot(gs[0, 4])
    ax.axis("off")
    ax.text(0, 0.95, "PDE solved on the die:", fontsize=12, weight="bold", va="top")
    ax.text(0, 0.80, r"$-\nabla\cdot(k\,t\,\nabla\theta) + h\,\theta = q$", fontsize=15, va="top")
    ax.text(0, 0.62, r"$\theta = T - T_{amb}$", fontsize=13, va="top")
    ax.text(0, 0.47, "edges: adiabatic (no heat leaves sideways)\n"
                     "heat leaves downward into the sink via h\n"
                     "heat is injected by the circuits via q", fontsize=11, va="top")
    ax.text(0, 0.18, "Materials here:\n" + "\n".join(
        f"  - {inc['material']}" for inc in p.meta["inclusions"]), fontsize=10, va="top")

    # ---------------- row 2: discretization
    title_row(1, f"2. FEM discretization  -  {mesh.t.shape[1]} triangles, {mesh.p.shape[1]} nodes "
                 f"(each grid cell split into {a.refine}x{a.refine} squares x 2 triangles)")
    ax = fig.add_subplot(gs[1, 0:2])
    tp = ax.tripcolor(tri, facecolors=fem["G_e"] * G_REF / p.thickness,
                      cmap="viridis", norm=LogNorm(), edgecolors="k", linewidth=0.15)
    ax.set_aspect("equal")
    ax.set_title("mesh: every triangle carries one constant k (P0), interfaces lie on edges", fontsize=11)
    ax.set_xlabel("x [mm]")
    fig.colorbar(tp, ax=ax, fraction=0.046).set_label("k  W/(m K)")
    # zoom box around the first oxide trench
    trench = next((i["rect"] for i in p.meta["inclusions"] if i["material"] == "oxide_trench"), None)
    dx = Lmm / p.n
    if trench is not None:
        x0, y0, w, h = trench
        inside = np.zeros_like(m)
        inside[y0:y0 + h, x0:x0 + w] = True
        iy, ix = np.nonzero(inside & m)              # trench cells that are on the die
        r, c = iy[len(iy) // 2], ix[len(ix) // 2]
        cx, cy = (c + 0.5) * dx, (r + 0.5) * dx      # a cell centre in the middle of the trench
    else:
        cx, cy = Lmm / 2, Lmm / 2
    half = 3 * dx
    zoom = (cx - half, cx + half, cy - half, cy + half)
    ax.add_patch(Rectangle((zoom[0], zoom[2]), 2 * half, 2 * half, fill=False, ec="red", lw=2))

    ax = fig.add_subplot(gs[1, 2])
    ax.tripcolor(tri, facecolors=fem["G_e"] * G_REF / p.thickness, cmap="viridis", norm=LogNorm(),
                 edgecolors="k", linewidth=0.6)
    ax.plot(X, Y, "o", ms=3, color="white", mec="k", mew=0.5)
    ax.set_xlim(zoom[0], zoom[1]), ax.set_ylim(zoom[2], zoom[3])
    ax.set_aspect("equal")
    ax.set_title("zoom (red box): nodes = unknowns\nT is linear inside each triangle (P1)", fontsize=11)
    ax.set_xlabel("x [mm]")

    ax = fig.add_subplot(gs[1, 3])
    nz = min(250, A.shape[0])
    ax.spy(A[:nz, :nz], markersize=1.2, color="navy")
    ax.set_title(f"system matrix A = K + M_h (first {nz} rows)\nfull size {A.shape[0]}x{A.shape[0]}, "
                 f"{A.nnz} nonzeros ({100*A.nnz/A.shape[0]**2:.2f}%)", fontsize=11)
    ax.set_xticks([]), ax.set_yticks([])

    ax = fig.add_subplot(gs[1, 4])
    ax.axis("off")
    ax.text(0, 0.95, "Assembly = 'heat as a circuit'", fontsize=12, weight="bold", va="top")
    ax.text(0, 0.82,
            "Each node is a circuit node with voltage = temperature.\n"
            "K: conductances between neighbouring nodes\n"
            "    (from k*t, triangle by triangle)\n"
            "M_h: a conductance from every node to ground\n"
            "    (the heat sink, from h)\n"
            "b: current sources at the nodes (from q)\n\n"
            "Solve the sparse linear system\n", fontsize=11, va="top")
    ax.text(0, 0.30, r"$A\,\mathbf{u} = \mathbf{b}$", fontsize=18, va="top")
    ax.text(0, 0.12, f"assembly {sol.info['t_assemble_s']*1e3:.0f} ms,  "
                     f"solve {sol.info['t_solve_s']*1e3:.0f} ms\n"
                     f"energy check (heat out - heat in): {sol.info['energy_residual']:.1e}",
            fontsize=10, va="top")

    # ---------------- row 3: solution
    title_row(2, f"3. Solve  -  peak rise {sol.peak_rise():.1f} K above ambient "
                 f"(T_max = {sol.T.max():.1f} C with T_amb = {p.T_amb:.0f} C)")
    ax = fig.add_subplot(gs[2, 0:2])
    tc = ax.tripcolor(tri, theta_nodes, shading="gouraud", cmap="magma")
    ax.triplot(tri, color="w", lw=0.08, alpha=0.5)
    ax.set_aspect("equal")
    ax.set_title("nodal FEM solution theta(x, y) (linear on each triangle)", fontsize=11)
    ax.set_xlabel("x [mm]")
    fig.colorbar(tc, ax=ax, fraction=0.046).set_label("theta [K]")

    ax3 = fig.add_subplot(gs[2, 2], projection="3d")
    ax3.plot_trisurf(tri, theta_nodes, cmap="magma", linewidth=0, antialiased=True)
    ax3.set_title("same field as a surface", fontsize=11)
    ax3.set_xlabel("x [mm]"), ax3.set_ylabel("y [mm]"), ax3.set_zlabel("theta [K]")
    ax3.view_init(elev=32, azim=-120)

    # cross-section through the trench
    ax = fig.add_subplot(gs[2, 3:5])
    if trench is not None and trench[2] < trench[3]:       # vertical slot -> horizontal cut
        ycut = cy
        sel = np.isclose(Y, ycut)
        order = np.argsort(X[sel])
        xs, ts = X[sel][order], theta_nodes[sel][order]
        row = min(int(ycut / dx), p.n - 1)
        line_k, xlabel = p.k[row], "x [mm]"
        cell_vals, cell_ok = sol.theta[row], m[row]
    else:                                                  # horizontal slot (or none) -> vertical cut
        xcut = cx
        sel = np.isclose(X, xcut)
        order = np.argsort(Y[sel])
        xs, ts = Y[sel][order], theta_nodes[sel][order]
        col = min(int(xcut / dx), p.n - 1)
        line_k, xlabel = p.k[:, col], "y [mm]"
        cell_vals, cell_ok = sol.theta[:, col], m[:, col]
    cc = (np.arange(p.n) + 0.5) * dx
    ax.plot(xs, ts, "-", color="crimson", lw=2, label="FEM nodal solution")
    ax.plot(cc[cell_ok], cell_vals[cell_ok], "o", color="k", ms=4, label="cell averages (training label)")
    axk = ax.twinx()
    axk.step(cc, np.where(cell_ok, line_k, np.nan), where="mid", color="tab:green", alpha=0.6)
    axk.set_yscale("log")
    axk.set_ylabel("k along the line [W/(m K)]", color="tab:green")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("theta [K]")
    ax.set_title("cross-section through the oxide trench: temperature has a sharp kink/jump\n"
                 "where k drops 100x, with no over/undershoot", fontsize=11)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
    ax.grid(alpha=0.3)

    # ---------------- row 4: network tensors
    title_row(3, "4. What the neural operator sees (input, 4 x N x N, dimensionless) "
                 "and must predict (output, 1 x N x N)")
    x = p.to_network_input()
    y = sol.to_network_target()
    cmaps = ["Greys_r", "viridis", "cividis", "inferno"]
    labels = ["mask", "log(k t / G_ref)", "log(h L$^2$ / G_ref)", "q L$^2$ / (G_ref dT_ref)"]
    for c in range(4):
        ax = fig.add_subplot(gs[3, c])
        im = ax.imshow(x[c], origin="lower", extent=(0, 1, 0, 1), cmap=cmaps[c], interpolation="nearest")
        ax.set_title(f"input ch {c}: {INPUT_CHANNELS[c]}\n{labels[c]}", fontsize=11)
        ax.set_xlabel("x / L")
        fig.colorbar(im, ax=ax, fraction=0.046)
    ax = fig.add_subplot(gs[3, 4])
    im = ax.imshow(np.ma.masked_where(~m, y[0]), origin="lower", extent=(0, 1, 0, 1), cmap="magma",
                   interpolation="nearest")
    ax.set_title(f"OUTPUT: theta / dT_ref\n(dT_ref = {DT_REF:.0f} K)", fontsize=11, weight="bold")
    ax.set_xlabel("x / L")
    fig.colorbar(im, ax=ax, fraction=0.046)

    fig.suptitle(f"From layout to temperature: one die through the FEM pipeline (seed {a.seed})",
                 fontsize=19, weight="bold", y=0.945)
    fig.savefig(a.save, dpi=110, bbox_inches="tight")
    print(f"saved {a.save}")


if __name__ == "__main__":
    main()

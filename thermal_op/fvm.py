"""Cell-centred finite-volume solver (the default) for the steady compact die model

    -div(G grad theta) + h theta = q,   adiabatic die edges.

This is the "heat as a circuit" picture made literal, the same discretization
HotSpot-style grid models use:

* one unknown per grid cell (cell-centred, so labels live exactly on the
  network's grid, no post-processing);
* between two neighbouring cells a thermal conductance equal to the
  *harmonic mean* of their sheet conductances. Two half-cells in series give
  1/G_face = 1/(2 G_i) + 1/(2 G_j) times the cell length, so this is the
  exact series resistance across a material interface;
* every cell has a conductance h * area to the heat sink (ground) and a heat
  source q * area (current source);
* no face across the die edge or into a cut-out (adiabatic).

The matrix is a symmetric M-matrix, so q >= 0 gives theta >= 0 with no
over/undershoot, and heat into the sink equals generated power exactly.

Solved in the dimensionless unit-square form (see representation.py). With
`refine` > 1 each cell is split into refine x refine sub-cells and the result
is block-averaged back to the input grid.
"""

from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .constants import DT_REF
from .representation import ThermalProblem, ThermalSolution


def _upsample(a: np.ndarray, r: int) -> np.ndarray:
    return a if r == 1 else np.repeat(np.repeat(a, r, axis=0), r, axis=1)


def _linear_solve(A: sp.csr_matrix, b: np.ndarray, method: str) -> np.ndarray:
    if method == "direct":
        return spla.spsolve(A.tocsc(), b)
    if method == "cg_amg":
        import pyamg  # optional dependency

        ml = pyamg.smoothed_aggregation_solver(A)
        x, info = spla.cg(A, b, M=ml.aspreconditioner(), rtol=1e-10, maxiter=500)
        if info != 0:
            raise RuntimeError(f"CG did not converge (info={info})")
        return x
    raise ValueError(f"unknown method {method!r}")


def assemble(G: np.ndarray, H: np.ndarray, Q: np.ndarray, mask: np.ndarray):
    """Build A theta = b on an (m, m) unit-square grid of dimensionless fields.

    Returns (A, b, idx) where idx[iy, ix] is the unknown number of a cell (-1
    outside the mask).
    """
    m = G.shape[0]
    area = (1.0 / m) ** 2
    idx = -np.ones((m, m), dtype=np.int64)
    idx[mask] = np.arange(int(mask.sum()))
    n = int(mask.sum())

    rows, cols, vals = [], [], []
    diag = H[mask] * area                     # conductance to the sink

    # horizontal (x) faces then vertical (y) faces between two in-die cells.
    # Face conductance in 2D: G_face * (face length / centre distance) = G_face.
    for a_sl, b_sl in (((slice(None), slice(0, -1)), (slice(None), slice(1, None))),
                       ((slice(0, -1), slice(None)), (slice(1, None), slice(None)))):
        both = mask[a_sl] & mask[b_sl]
        ga, gb = G[a_sl][both], G[b_sl][both]
        gf = 2.0 * ga * gb / (ga + gb)        # harmonic mean
        ia, ib = idx[a_sl][both], idx[b_sl][both]
        rows += [ia, ib]
        cols += [ib, ia]
        vals += [-gf, -gf]
        np.add.at(diag, ia, gf)
        np.add.at(diag, ib, gf)

    rows.append(np.arange(n))
    cols.append(np.arange(n))
    vals.append(diag)
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    b = Q[mask] * area
    return A, b, idx


def solve_fvm(problem: ThermalProblem, refine: int = 1, method: str = "direct",
              keep_fem: bool = False) -> ThermalSolution:
    t0 = time.perf_counter()
    n, r = problem.n, int(refine)
    m = n * r
    G_hat, H_hat, Q_hat = problem.nondim()
    mask_f = _upsample(problem.mask, r)
    A, b, idx = assemble(_upsample(G_hat, r), _upsample(H_hat, r), _upsample(Q_hat, r), mask_f)
    t1 = time.perf_counter()

    u = _linear_solve(A, b, method)
    t2 = time.perf_counter()

    H_f = _upsample(H_hat, r)[mask_f] / m**2
    energy_residual = float((H_f * u).sum() - b.sum()) / max(abs(b.sum()), 1e-300)

    fine = np.zeros((m, m))
    fine[mask_f] = u
    coarse = fine.reshape(n, r, n, r).mean(axis=(1, 3))
    theta = np.where(problem.mask, coarse * DT_REF, 0.0)

    info = {
        "scheme": "fvm",
        "refine": r,
        "n_dofs": int(A.shape[0]),
        "t_assemble_s": t1 - t0,
        "t_solve_s": t2 - t1,
        "energy_residual": energy_residual,
        "method": method,
    }
    if keep_fem:
        info["fem"] = {"A": A, "b": b, "u": u, "idx": idx, "fine_grid": fine}
    return ThermalSolution(theta=theta, T_amb=problem.T_amb, info=info)

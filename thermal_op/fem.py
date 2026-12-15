"""Finite-element solver (scikit-fem), kept as an independent cross-check of the
finite-volume solver in fvm.py (the default). Same PDE: for the steady compact die model

    -div(G grad theta) + h theta = q,   adiabatic edges.

Design choices
--------------
* Solved in the dimensionless unit-square form (see representation.py), so the
  mesh and basis are identical for every die size and can be cached.
* Linear (P1) triangles on a structured right-triangle mesh whose square cells
  coincide with the input grid (optionally refined `refine` times). Coefficients
  are piecewise constant per element (P0), so every material interface lies on
  mesh edges: no smearing and no special interface treatment needed.
* The reaction term h*theta uses a lumped mass matrix. With right triangles the
  P1 stiffness is an M-matrix, so with lumping the whole system is an M-matrix
  and the discrete maximum principle holds: q >= 0 gives theta >= 0 with no
  over/undershoots at sharp k or h jumps. (This is the classical-solver
  counterpart of the "no Gibbs ringing" property discussed in the project.)
* Output is the cell average of the P1 solution, block-averaged back to the
  input resolution, so labels live on the same grid as the inputs.
"""

from __future__ import annotations

import time
from functools import lru_cache

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from skfem import Basis, BilinearForm, ElementTriP0, ElementTriP1, LinearForm, MeshTri, asm
from skfem.helpers import dot, grad

from .representation import ThermalProblem, ThermalSolution
from .constants import DT_REF


@BilinearForm
def _stiffness(u, v, w):
    return w.G * dot(grad(u), grad(v))


@BilinearForm
def _reaction(u, v, w):
    return w.H * u * v


@LinearForm
def _load(v, w):
    return w.Q * v


def _cell_index(mesh: MeshTri, m: int) -> np.ndarray:
    """Flat index iy*m + ix of the grid cell containing each triangle."""
    c = mesh.p[:, mesh.t].mean(axis=1)                 # (2, n_elem) centroids
    ix = np.clip((c[0] * m).astype(int), 0, m - 1)
    iy = np.clip((c[1] * m).astype(int), 0, m - 1)
    return iy * m + ix


@lru_cache(maxsize=8)
def _full_square(m: int):
    """Cached mesh/basis/cell map for an unmasked m x m unit square."""
    xs = np.linspace(0.0, 1.0, m + 1)
    mesh = MeshTri.init_tensor(xs, xs)
    basis = Basis(mesh, ElementTriP1())
    return mesh, basis, basis.with_element(ElementTriP0()), _cell_index(mesh, m)


def _build(mask_fine: np.ndarray):
    m = mask_fine.shape[0]
    mesh, basis, basis0, cell = _full_square(m)
    if mask_fine.all():
        return mesh, basis, basis0, cell
    keep = mask_fine.ravel()[cell]
    mesh = mesh.remove_elements(np.flatnonzero(~keep))
    basis = Basis(mesh, ElementTriP1())
    return mesh, basis, basis.with_element(ElementTriP0()), _cell_index(mesh, m)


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


def solve_fem(problem: ThermalProblem, refine: int = 1, method: str = "direct",
          keep_fem: bool = False) -> ThermalSolution:
    """Solve one problem. `refine` subdivides each input cell into refine x refine
    FEM cells (more accurate labels, same output resolution). With keep_fem=True,
    info["fem"] holds the mesh, system matrix, load vector and nodal solution
    (for inspection/plots; not JSON-serializable)."""
    t0 = time.perf_counter()
    n, r = problem.n, int(refine)
    m = n * r
    G_hat, H_hat, Q_hat = problem.nondim()
    mask_f = _upsample(problem.mask, r)
    mesh, basis, basis0, cell = _build(mask_f)

    # P0 coefficients, one value per triangle
    G_e = _upsample(G_hat, r).ravel()[cell]
    H_e = _upsample(H_hat, r).ravel()[cell]
    Q_e = _upsample(Q_hat, r).ravel()[cell]

    K = asm(_stiffness, basis, G=basis0.interpolate(G_e))
    M = asm(_reaction, basis, H=basis0.interpolate(H_e))
    M_lumped = sp.diags(np.asarray(M.sum(axis=1)).ravel())
    b = asm(_load, basis, Q=basis0.interpolate(Q_e))
    A = (K + M_lumped).tocsr()
    t1 = time.perf_counter()

    u = _linear_solve(A, b, method)            # nodal theta_hat
    t2 = time.perf_counter()

    # energy balance: heat into the sink == heat generated (exact up to round-off)
    energy_residual = float((M_lumped @ u).sum() - b.sum()) / max(abs(b.sum()), 1e-300)

    # P1 value at a triangle centroid = mean of its vertex values; two equal-area
    # triangles per fine cell -> average them, then block-average to the input grid.
    u_e = u[mesh.t].mean(axis=0)
    sums = np.bincount(cell, weights=u_e, minlength=m * m)
    counts = np.bincount(cell, minlength=m * m)
    fine = np.divide(sums, counts, out=np.zeros(m * m), where=counts > 0).reshape(m, m)
    coarse = fine.reshape(n, r, n, r).mean(axis=(1, 3))
    theta = np.where(problem.mask, coarse * DT_REF, 0.0)

    info = {
        "refine": r,
        "n_dofs": int(basis.N),
        "n_elements": int(mesh.t.shape[1]),
        "t_assemble_s": t1 - t0,
        "t_solve_s": t2 - t1,
        "energy_residual": energy_residual,
        "method": method,
        "scheme": "fem",
    }
    if keep_fem:
        info["fem"] = {"mesh": mesh, "A": A, "K": K, "M_lumped": M_lumped, "b": b,
                       "u": u, "G_e": G_e, "H_e": H_e, "Q_e": Q_e, "cell": cell, "fine_grid": fine}
    return ThermalSolution(theta=theta, T_amb=problem.T_amb, info=info)

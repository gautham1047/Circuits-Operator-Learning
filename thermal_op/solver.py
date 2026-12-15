"""Single entry point for solving a ThermalProblem.

scheme="fvm" (default): cell-centred finite volumes with harmonic-mean face
    conductances (fvm.py). Exact match to the network's grid; fast; numpy/scipy only.
scheme="fem": P1 finite elements via scikit-fem (fem.py). Kept as an
    independent cross-check, and for future unstructured / 3D meshes.
"""

from __future__ import annotations

from .fvm import solve_fvm
from .representation import ThermalProblem, ThermalSolution


def solve(problem: ThermalProblem, refine: int = 1, method: str = "direct",
          scheme: str = "fvm", keep_fem: bool = False) -> ThermalSolution:
    if scheme == "fvm":
        return solve_fvm(problem, refine=refine, method=method, keep_fem=keep_fem)
    if scheme == "fem":
        from .fem import solve_fem  # scikit-fem imported only when asked for

        return solve_fem(problem, refine=refine, method=method, keep_fem=keep_fem)
    raise ValueError(f"unknown scheme {scheme!r}")

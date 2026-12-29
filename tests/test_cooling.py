"""Uneven cooling (cooling.py): limits, symmetry, and the no-spreading control."""

import numpy as np
import pytest
import torch

from thermal_op.cooling import CASES, RAMP_K, LocalThermal, with_cooling
from thermal_op.placement import KernelThermal, SolverThermal

PKG = dict(side=25e-3, t_die=400e-6, k_die=130.0, t_tim=30e-6, k_tim=8.0, t_spr=3e-3,
           side_spr=45e-3, t_sink=6e-3, side_sink=90e-3, r_convec=0.03)


def _q(n=16, seed=0):
    return torch.from_numpy(np.random.default_rng(seed).random((n, n)) * 1e6)


def test_background_adds_and_reference_is_unchanged():
    q = _q()
    base, ramp = (SolverThermal(with_cooling(PKG, c), 16)(q) for c in ("lidless", "lidless-coolant"))
    d = (ramp - base).numpy()
    assert np.allclose(d, d[0]) and d[0, 0] == pytest.approx(RAMP_K / 32) and d[0, -1] == pytest.approx(RAMP_K * 31 / 32)
    assert torch.equal(SolverThermal(PKG, 16)(q), SolverThermal(with_cooling(PKG, "reference"), 16)(q))


def test_worn_tim_heats_its_side_and_stays_symmetric():
    p = with_cooling(PKG, "worn-tim")
    s = SolverThermal(p, 16)
    th, ref = (m(torch.full((16, 16), 5e5, dtype=torch.float64)).numpy() for m in (s, SolverThermal(PKG, 16)))
    assert (th - ref)[:, :5].min() > 2.0 > np.abs((th - ref)[:, 12:]).max()
    a, b = _q(seed=1), _q(seed=2)
    assert float((s(a) * b).sum()) == pytest.approx(float((s(b) * a).sum()), rel=1e-9)
    assert np.allclose(KernelThermal(p, 16)(a).numpy(), s(a).numpy(), rtol=1e-4)


@pytest.mark.parametrize("case", [c for c in CASES if c.startswith("lidless")])
def test_local_control_matches_solver_for_even_power(case):
    p = {**with_cooling(PKG, case), "side_spr": PKG["side"], "side_sink": PKG["side"]}     # no overhang: purely vertical
    q = torch.full((16, 16), 4.8e5, dtype=torch.float64)
    assert np.allclose(LocalThermal(p, 16)(q).numpy(), SolverThermal(p, 16)(q).numpy(), rtol=1e-6)

"""Correctness checks for the FEM solver and the representations.  Run: pytest -q"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from thermal_op import GeneratorConfig, ThermalProblem, from_network_output, generate_problem, solve  # noqa: E402
from thermal_op.dataset import load_raw, to_network_arrays, write_dataset  # noqa: E402
from thermal_op.layouts import splat_bilinear  # noqa: E402


def uniform_problem(n=16, q=1e6, k=148.0, h=3e4, side=2e-3, t=200e-6):
    return ThermalProblem(side=side, thickness=t, q=np.full((n, n), q),
                          k=np.full((n, n), k), h=np.full((n, n), h))


SCHEMES = ["fvm", "fem"]


@pytest.mark.parametrize("scheme", SCHEMES)
def test_uniform_is_q_over_h(scheme):
    p = uniform_problem()
    s = solve(p, scheme=scheme)
    np.testing.assert_allclose(s.theta, 1e6 / 3e4, rtol=1e-10)


def half_heated_exact(x, L, q0, G, h):
    """1D: G theta'' - h theta + q = 0, q = q0 on x < L/2, adiabatic ends."""
    lam, a = np.sqrt(h / G), L / 2
    c = np.cosh(lam * a)
    left = q0 / h * (1 - np.cosh(lam * x) / (2 * c))
    right = q0 / (2 * h) * np.cosh(lam * (L - x)) / c
    return np.where(x < a, left, right)


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("refine", [1, 2])
def test_matches_1d_analytic(refine, scheme):
    n, L, q0, k, t, h = 128, 2e-3, 1e6, 148.0, 200e-6, 3e4
    q = np.zeros((n, n))
    q[:, : n // 2] = q0
    p = ThermalProblem(side=L, thickness=t, q=q, k=np.full((n, n), k), h=np.full((n, n), h))
    s = solve(p, refine=refine, scheme=scheme)
    x = (np.arange(n) + 0.5) * L / n
    exact = half_heated_exact(x, L, q0, k * t, h)
    err = np.abs(s.theta - exact[None, :]).max() / exact.max()
    assert err < 2e-3, err
    # the field must (almost) not vary along y
    assert np.ptp(s.theta, axis=0).max() < 1e-4 * exact.max()  # tiny mesh-diagonal bias


@pytest.mark.parametrize("scheme", SCHEMES)
def test_refinement_converges(scheme):
    n, L, q0, k, t, h = 32, 2e-3, 1e6, 148.0, 200e-6, 3e4
    q = np.zeros((n, n))
    q[:, : n // 2] = q0
    p = ThermalProblem(side=L, thickness=t, q=q, k=np.full((n, n), k), h=np.full((n, n), h))
    # exact cell averages by fine quadrature
    xf = (np.arange(n * 64) + 0.5) * L / (n * 64)
    exact = half_heated_exact(xf, L, q0, k * t, h).reshape(n, 64).mean(axis=1)
    errs = [np.abs(solve(p, refine=r, scheme=scheme).theta[0] - exact).max() for r in (1, 2, 4)]
    assert errs[0] > errs[1] > errs[2]


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("seed", range(5))
def test_energy_balance_and_max_principle(seed, scheme):
    cfg = GeneratorConfig(resolution=48, notch_prob=0.5, trench_prob=1.0)
    p = generate_problem(np.random.default_rng(seed), cfg)
    s = solve(p, refine=2, scheme=scheme)
    assert abs(s.info["energy_residual"]) < 1e-9
    # cell-averaged balance: heat into the sink == generated power (to discretization error)
    sink = np.sum((p.h * s.theta)[p.mask]) * p.dx**2
    tol = 1e-9 if scheme == "fvm" else 2e-2   # FVM balances exactly cell by cell
    assert abs(sink - p.total_power()) / p.total_power() < tol
    # q >= 0 -> theta >= 0 everywhere, no undershoot at oxide trenches
    assert s.theta[p.mask].min() > 0
    assert np.all(s.theta[~p.mask] == 0)


@pytest.mark.parametrize("seed", range(4))
def test_fvm_matches_fem(seed):
    """Two independent discretizations agree on realistic dies (incl. trenches)."""
    cfg = GeneratorConfig(resolution=32, notch_prob=0.5, trench_prob=1.0)
    p = generate_problem(np.random.default_rng(seed), cfg)
    a = solve(p, refine=8, scheme="fvm").theta
    b = solve(p, refine=8, scheme="fem").theta
    # largest gap sits inside 1-cell oxide trenches and shrinks ~3x per refinement
    assert np.abs(a - b).max() / a.max() < 1.5e-2
    assert np.median(np.abs(a - b)) / a.max() < 1e-3


def test_size_scaling_invariance():
    """Same dimensionless problem at different physical sizes -> same theta_hat."""
    rng = np.random.default_rng(0)
    n = 24
    q, k, h = rng.uniform(1e5, 1e6, (n, n)), rng.uniform(50, 200, (n, n)), rng.uniform(1e4, 5e4, (n, n))
    a = ThermalProblem(side=2e-3, thickness=200e-6, q=q, k=k, h=h)
    # double the side: keep G, scale h and q by 1/4 -> identical dimensionless fields
    b = ThermalProblem(side=4e-3, thickness=200e-6, q=q / 4, k=k, h=h / 4)
    np.testing.assert_allclose(a.to_network_input(), b.to_network_input(), rtol=1e-5)
    np.testing.assert_allclose(solve(a).theta, solve(b).theta, rtol=1e-8)


def test_network_roundtrip():
    p = generate_problem(np.random.default_rng(3), GeneratorConfig(resolution=32, notch_prob=1.0))
    s = solve(p)
    x, y = p.to_network_input(), s.to_network_target()
    assert x.shape == (4, 32, 32) and y.shape == (1, 32, 32)
    assert np.all(x[:, ~p.mask] == 0)
    np.testing.assert_allclose(from_network_output(p, y).theta, s.theta, rtol=1e-6)


def test_splat_conserves_weight():
    rng = np.random.default_rng(0)
    pts, w = rng.uniform(0, 1, (1000, 2)), rng.uniform(0, 1, 1000)
    np.testing.assert_allclose(splat_bilinear(pts[:, 0], pts[:, 1], w, 17).sum(), w.sum())


def test_dataset_roundtrip(tmp_path):
    cfg = GeneratorConfig(resolution=16)
    out = write_dataset(tmp_path / "d", 10, cfg, seed=7, refine=1, workers=1, shard_size=4, progress=False)
    raw = load_raw(out)
    assert raw["q"].shape == (10, 16, 16) and len(raw["info"]["shards"]) == 3
    x, y, sc = to_network_arrays(raw)
    assert x.shape == (10, 4, 16, 16) and y.shape == (10, 1, 16, 16)
    np.testing.assert_allclose(x[:, 3][x[:, 0] > 0].reshape(10, -1).mean(1), 1.0, rtol=1e-4)
    # sample 0 is reproducible from its seed alone
    p = generate_problem(np.random.default_rng(7), cfg)
    np.testing.assert_allclose(raw["theta"][0], solve(p, refine=1).theta, rtol=1e-5)

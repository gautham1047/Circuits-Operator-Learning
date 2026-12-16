"""Multi-layer package model: HotSpot regression, energy balance, adjoint gradients."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from compare_hotspot import power_grid, read_flp, read_ptrace  # noqa: E402
from thermal_op.stack import Stack, StackModel  # noqa: E402

DATA = ROOT / "tests" / "data"


@pytest.fixture(scope="module")
def ev6():
    blocks = read_flp(DATA / "ev6.flp")
    P, W, H = power_grid(blocks, read_ptrace(DATA / "ev6_gcc_mean.ptrace"), 64)
    return P, W, H, StackModel(Stack.hotspot_default(), W, H, 64, 64)


def test_matches_hotspot_grid_model(ev6):
    P, W, H, model = ev6
    hotspot = np.load(DATA / "hotspot_ev6_die_64.npy").astype(np.float64) - 318.15
    ours = model.die_rise(P)
    assert np.abs(ours - hotspot).max() < 0.5          # kelvin; HotSpot prints 0.01 K
    assert abs(ours.max() - hotspot.max()) < 0.5


def test_energy_balance(ev6):
    P, W, H, model = ev6
    u = model.solve(P)
    sink = model.idx[-1][model.masks[-1]]
    to_ambient = float((model.g_amb * u[sink]).sum())
    assert abs(to_ambient - P.sum()) / P.sum() < 1e-9
    assert u.min() > 0


def test_adjoint_gradient_matches_finite_differences(ev6):
    P, W, H, model = ev6
    J, g = model.grad_smooth_max(P, beta=2.0)
    rng = np.random.default_rng(0)
    for _ in range(6):
        i, j = rng.integers(64, size=2)
        e = 1e-4
        Pp, Pm = P.copy(), P.copy()
        Pp[i, j] += e
        Pm[i, j] -= e
        fd = (model.grad_smooth_max(Pp)[0] - model.grad_smooth_max(Pm)[0]) / (2 * e)
        assert abs(fd - g[i, j]) <= 1e-6 * abs(fd)

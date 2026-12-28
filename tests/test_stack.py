"""Multi-layer package model: HotSpot regression, energy balance, adjoint gradients."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from compare_hotspot import power_grid, read_flp, read_ptrace  # noqa: E402
from thermal_op.stack import Layer, Stack, StackModel, refine_stack  # noqa: E402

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


def test_sublayers_approach_the_3d_solution():
    """A cosine power pattern has a closed-form 3D response (laterally insulated slab, all layers die-sized)."""
    side, n, mode = 25e-3, 24, 6
    base = Stack([Layer("die", 400e-6, 130.0), Layer("tim", 30e-6, 8.0), Layer("spreader", 3e-3, 400.0),
                  Layer("sink", 6e-3, 400.0)], r_convec=0.1)
    k = 2 * n / side * np.sin(np.pi * mode / n / 2)                       # the grid's own wavenumber
    z = base.r_convec * side ** 2
    for l in reversed(base.layers):
        t = np.tanh(k * l.thickness)
        z = (z + t / (l.k * k)) / (1 + z * l.k * k * t)
    q = np.tile(np.cos(np.pi * mode * (np.arange(n) + 0.5) / n), (n, 1))
    gain = lambda s: (StackModel(s, side, side, n, n).die_rise(q * (side / n) ** 2) * q).sum() / (q * q).sum() / z
    one, ref, fine = gain(base), gain(refine_stack(base)), gain(refine_stack(base, 10, 10, 6, 1.4))
    assert one < 0.85 < ref < fine < 1.0
    assert fine > 0.93

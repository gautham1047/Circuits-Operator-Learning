"""Heat-instead-of-density: charges, kernels and the predicted equilibria."""

import numpy as np
import pytest

from thermal_op.charge_density import charge_multipliers, segregated_equilibrium
from thermal_op.kernels import impedance_compact, impedance_thin_die, stiffness
from thermal_op.package import make_stack
from thermal_op.stack import StackModel

PKG = dict(side=25e-3, t_die=400e-6, k_die=130.0, t_tim=30e-6, k_tim=8.0, t_spr=3e-3, side_spr=45e-3,
           t_sink=6e-3, side_sink=90e-3, r_convec=0.03)


@pytest.fixture
def cells():
    rng = np.random.default_rng(0)
    area = rng.uniform(1.0, 4.0, 5000)
    return area, area * np.exp(rng.uniform(np.log(0.05), np.log(10), 5000))


def test_uniform_power_makes_heat_and_density_charges_identical():
    area = np.linspace(1.0, 3.0, 50)
    g, gf = charge_multipliers("power", area, 0.7 * area, free=10.0)
    assert np.allclose(g, 1.0) and gf == 1.0


@pytest.mark.parametrize("arm", ["mixed", "waterfill"])
def test_mixed_charges_use_the_whitespace_budget_and_never_shrink_cells(cells, arm):
    area, power = cells
    free = 0.35 * area.sum()
    g, gf = charge_multipliers(arm, area, power, free, whitespace=0.8)
    assert (g >= 1.0).all()                                       # charge >= area, so no bin can overfill
    assert np.isclose((area * (g - 1)).sum(), 0.8 * free, rtol=1e-3)
    assert np.isclose(gf, 0.2, atol=2e-3)


def test_power_charge_flattens_power_but_overfills_area(cells):
    area, power = cells
    die = area.sum() / 0.7
    rho, q, of = segregated_equilibrium(area, power, die, "power")
    assert np.allclose(q, 1.0)
    assert rho.max() > 5 and of > 0.2
    for arm in ("density", "mixed", "waterfill"):
        rho, q_arm, of = segregated_equilibrium(area, power, die, arm)
        assert rho.max() <= 1.0 + 1e-6 and of < 1e-6
    # waterfilling has the lowest peak power density of the legal arms
    peaks = {a: segregated_equilibrium(area, power, die, a)[1].max() for a in ("density", "mixed", "waterfill")}
    assert peaks["waterfill"] < peaks["mixed"] < peaks["density"]


def test_impedance_matches_the_solver_and_thin_die_does_not():
    n, L = 64, PKG["side"]
    model = StackModel(make_stack(PKG), L, L, n, n)
    x = (np.arange(n) + 0.5) / n
    for m in (4, 8, 16):
        q = np.outer(np.ones(n), np.cos(np.pi * m * x))
        z = (q * model.die_rise(q * (L / n) ** 2)).sum() / (q * q).sum()
        assert z == pytest.approx(impedance_compact(np.pi * m / L, PKG), rel=0.06)
    k1 = np.pi / L
    assert stiffness(k1, impedance_compact(k1, PKG), PKG) < 0.03          # density would be 1
    assert impedance_thin_die(k1, PKG) > 5 * impedance_compact(k1, PKG)

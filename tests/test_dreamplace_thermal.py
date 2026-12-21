"""DREAMPlace thermal adapter, with a stand-in placement database (DREAMPlace itself
is not needed for these)."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from thermal_op.dreamplace_thermal import ThermalInflation, ThermalTerm, exact_peak, power_from_csv, synthetic_power
from thermal_op.package import hotspot_params
from thermal_op.placement import SolverThermal

N = 16


def fake_db(n_mov=300, n_fix=4, n_fill=50, seed=0):
    rng = np.random.default_rng(seed)
    nphys = n_mov + n_fix
    sx = np.concatenate([rng.uniform(4, 12, n_mov), rng.uniform(80, 120, n_fix), np.full(n_fill, 8.0)])
    sy = np.concatenate([np.full(n_mov, 12.0), rng.uniform(80, 120, n_fix), np.full(n_fill, 12.0)])
    return SimpleNamespace(num_movable_nodes=n_mov, num_physical_nodes=nphys, num_nodes=nphys + n_fill,
                           node_size_x=sx, node_size_y=sy, xl=0.0, yl=0.0, xh=1000.0, yh=1000.0)


def positions(db, seed=1):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 900, db.num_nodes)
    y = rng.uniform(0, 900, db.num_nodes)
    return torch.tensor(np.concatenate([x, y]))


def test_synthetic_power_total_and_modules():
    db = fake_db()
    p = synthetic_power(db, 50.0, seed=3, block=100)
    assert p.sum() == pytest.approx(50.0) and np.all(p >= 0) and len(p) == db.num_physical_nodes
    dens = p[:300] / (db.node_size_x[:300] * db.node_size_y[:300])
    assert len(np.unique(np.round(dens / dens.min(), 6))) == 3          # one activity per 100-cell module


def test_term_ignores_fillers_and_matches_exact_peak():
    db = fake_db()
    side = 10e-3
    params = hotspot_params(side=side)
    p = synthetic_power(db, 30.0)
    term = ThermalTerm(db, p, side, SolverThermal(params, N), n=N)
    pos = positions(db)
    J = term(pos)
    pos2 = pos.clone()
    pos2[db.num_physical_nodes:db.num_nodes] += 50.0                     # move fillers (x) only
    assert float(term(pos2)) == pytest.approx(float(J))
    peak, theta = exact_peak(db, pos.numpy(), p, side, params, n=N)
    assert peak == pytest.approx(float(theta.max())) and float(J) >= peak


def test_term_gradient_and_linearization():
    db = fake_db()
    side = 10e-3
    term = ThermalTerm(db, synthetic_power(db, 30.0), side, SolverThermal(hotspot_params(side=side), N),
                       n=N, every=3)
    pos = positions(db).requires_grad_(True)
    J = term(pos)
    (g,) = torch.autograd.grad(J, pos)
    assert torch.all(g[db.num_physical_nodes:db.num_nodes] == 0) and g.abs().sum() > 0
    lin = term.linearized(pos)                                           # first call: exact
    assert float(lin) == pytest.approx(float(J), rel=1e-9)


def test_inflation_map_is_relative_temperature():
    db = fake_db()
    side = 10e-3
    infl = ThermalInflation(db, synthetic_power(db, 30.0), side, SolverThermal(hotspot_params(side=side), N),
                            n=N, percentile=50.0)
    m = infl.thermal_map(positions(db))
    assert m.shape == (N, N)
    assert float(m.median()) == pytest.approx(1.0, abs=0.05) and float(m.max()) > 1.0
    assert len(infl.rounds) == 1


def test_power_from_csv(tmp_path):
    db = fake_db(n_mov=3, n_fix=1, n_fill=2)
    db.node_names = np.array([b"u1", b"a\\[0\\]", b"u3", b"tap0", b"f0", b"f1"])
    csv = tmp_path / "p.csv"
    csv.write_text("# die 0 0 10 10\nu1,0,0,1,1,NAND2_X1,2e-6\na[0],0,0,1,1,DFF_X1,6e-6\nnot_placed,0,0,1,1,X,1\n")
    p = power_from_csv(db, csv)
    assert p.tolist() == pytest.approx([2e-6, 6e-6, 0.0, 0.0])          # escaped name matched, missing ones zero
    assert power_from_csv(db, csv, 8.0).tolist() == pytest.approx([2.0, 6.0, 0.0, 0.0])

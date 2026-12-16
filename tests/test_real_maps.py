"""Real-design power maps: loading OpenROAD dumps, rasterizing, composing dies."""

from pathlib import Path

import numpy as np

from thermal_op.package import load_package_raw, package_problem_at, solve_package, write_package_dataset
from thermal_op.layouts import GeneratorConfig
from thermal_op.real_maps import ComposeConfig, _orient, block_map, compose_die, load_blocks

DATA = Path(__file__).parent / "data" / "orfs"


def test_load_gcd():
    (b,) = load_blocks(DATA)
    assert b.name == "nangate45_gcd" and len(b.power) == 692 and b.meta["n_macros"] == 0
    assert np.isclose(b.total_power, b.meta["total_power_w"], rtol=1e-4)
    assert 0 <= b.x.min() and b.x.max() <= b.width and 0 <= b.y.min() and b.y.max() <= b.height


def test_block_map_conserves_power():
    (b,) = load_blocks(DATA)
    q, side = block_map(b, 32)
    assert np.isclose(q.sum() * (side / 32) ** 2, b.total_power, rtol=1e-9)


def test_orientations_stay_inside():
    (b,) = load_blocks(DATA)
    for k in range(4):
        for flip in (False, True):
            x, y, w, h = _orient(b, k, flip)
            assert x.min() >= -1e-12 and x.max() <= w + 1e-12 and y.min() >= -1e-12 and y.max() <= h + 1e-12


def test_compose_conserves_power_and_no_overlap():
    blocks = load_blocks(DATA)
    rng = np.random.default_rng(3)
    cfg = ComposeConfig(resolution=32, leakage_w_cm2=(1.0, 1.0 + 1e-9))
    for _ in range(5):
        q, side, meta = compose_die(rng, blocks, cfg)
        rects = meta["rects_m"]
        for i, (a, c, w, h) in enumerate(rects):
            assert a >= 0 and c >= 0 and a + w <= side * (1 + 1e-12) and c + h <= side * (1 + 1e-12)
            for a2, c2, w2, h2 in rects[i + 1:]:
                assert a + w <= a2 or a2 + w2 <= a or c + h <= c2 or c2 + h2 <= c
        cell_power = (q - 1e4).sum() * (side / 32) ** 2
        assert cell_power > 0 and len(meta["blocks"]) == len(rects)


def test_real_dataset_round_trip(tmp_path):
    write_package_dataset(tmp_path, n_packages=2, maps_per_package=2, gcfg=GeneratorConfig(resolution=16),
                          workers=1, progress=False, source=str(DATA))
    raw = load_package_raw(tmp_path)
    assert raw["info"]["power_source"].endswith("orfs")
    for i in range(4):
        p = package_problem_at(raw, i)
        assert p.side < 2e-3                         # true-scale dies from tiny gcd blocks
        assert np.allclose(solve_package(p), raw["theta"][i], rtol=1e-5, atol=1e-6)


def test_macro_power_spread_over_footprint():
    from thermal_op.real_maps import _spread_macros
    x, y = np.array([10.0, 50.0]), np.array([10.0, 50.0])
    w, h, p = np.array([1.0, 20.0]), np.array([1.0, 40.0]), np.array([1e-6, 1e-3])
    X, Y, P, nm = _spread_macros(x, y, w, h, p, 5.0)
    assert nm == 1 and np.isclose(P.sum(), p.sum()) and len(P) == 1 + 4 * 8
    m = P > 1.01e-6
    assert X[m].min() > 40 and X[m].max() < 60 and Y[m].min() > 30 and Y[m].max() < 70

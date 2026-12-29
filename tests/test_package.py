"""Multi-layer package dataset: round trip, linear power normalization, and
agreement with the HotSpot-validated StackModel."""

import numpy as np
import pytest

from thermal_op.layouts import GeneratorConfig
from thermal_op.package import (
    INPUT_CHANNELS, PARAM_NAMES, PackageConfig, PackageProblem, hotspot_params, load_package_raw,
    make_stack, package_network_arrays, package_problem_at, sample_params, solve_package,
    write_package_dataset,
)
from thermal_op.stack import Stack, StackModel


def test_hotspot_params_match_stack_default():
    a, b = make_stack(hotspot_params()), Stack.hotspot_default()
    assert a.r_convec == b.r_convec
    for la, lb in zip(a.layers, b.layers):
        assert (la.thickness, la.k, la.side) == (lb.thickness, lb.k, lb.side)


def test_sampled_geometry_is_valid():
    rng = np.random.default_rng(1)
    for _ in range(200):
        p = sample_params(rng, PackageConfig())
        PackageProblem(q=np.ones((4, 4)), params=p)      # raises if nesting is wrong
        assert all(v > 0 for v in p.values())


@pytest.fixture(scope="module")
def small_dataset(tmp_path_factory):
    d = tmp_path_factory.mktemp("pkg")
    write_package_dataset(d, n_packages=3, maps_per_package=2, gcfg=GeneratorConfig(resolution=16),
                          seed=5, workers=1, shard_size=4, progress=False)
    return load_package_raw(d)


def test_dataset_round_trip(small_dataset):
    raw = small_dataset
    assert raw["q"].shape == (6, 16, 16) and raw["params"].shape == (6, len(PARAM_NAMES))
    assert len(raw["info"]["shards"]) == 2
    for i in (0, 5):
        p = package_problem_at(raw, i)
        th = solve_package(p)
        assert np.allclose(th, raw["theta"][i], rtol=1e-5, atol=1e-5)


def test_network_arrays_invert_exactly(small_dataset):
    raw = small_dataset
    x, y, s, pv = package_network_arrays(raw)
    assert x.shape == (6, len(INPUT_CHANNELS), 16, 16) and y.shape == (6, 1, 16, 16)
    assert np.allclose(x[:, 0].mean(axis=(1, 2)), 1.0, rtol=1e-5)
    assert np.allclose(x[:, 1:, 0, 0], pv) and np.allclose(x[:, 1:].std(axis=(2, 3)), 0, atol=1e-6)
    assert np.allclose(y[:, 0] * s[:, None, None] * 10.0, raw["theta"], rtol=1e-5)


def test_linear_in_power():
    p = PackageProblem(q=np.random.default_rng(0).uniform(1e5, 1e6, (16, 16)), params=hotspot_params())
    m = p.model()
    a = solve_package(p, m)
    p2 = PackageProblem(q=3.0 * p.q, params=p.params)
    assert np.allclose(solve_package(p2, m), 3.0 * a, rtol=1e-12)


def test_relabel_matches_sublayered_generation(tmp_path):
    """Relabelling keeps the power maps and gives what generating with sublayers gives, gradients included."""
    from dataclasses import replace

    from thermal_op.gradients import load_gradients, write_gradients
    from thermal_op.package import LARGE_PACKAGE, load_package_raw, relabel_dataset, write_package_dataset

    gcfg = GeneratorConfig(resolution=16, family="soc")
    kw = dict(pcfg=replace(LARGE_PACKAGE), gcfg=gcfg, seed=3, workers=1, shard_size=3, progress=False)
    write_package_dataset(tmp_path / "old", 2, 2, **kw)
    write_package_dataset(tmp_path / "new", 2, 2, sublayers=True, **kw)
    relabel_dataset(tmp_path / "old", tmp_path / "re", beta=2.0, workers=1, log=lambda m: None)
    old, new, re = (load_package_raw(tmp_path / d) for d in ("old", "new", "re"))
    assert np.array_equal(old["q"], re["q"]) and re["info"]["sublayers"]
    assert np.allclose(re["theta"], new["theta"], rtol=1e-4)
    assert (re["theta"].max((1, 2)) > old["theta"].max((1, 2))).all()
    write_gradients(tmp_path / "new", workers=1, progress=False)
    assert np.allclose(load_gradients(tmp_path / "new")[0], load_gradients(tmp_path / "re")[0], rtol=1e-3, atol=1e-6)

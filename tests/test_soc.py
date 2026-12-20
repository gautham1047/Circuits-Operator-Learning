"""Industry-size floorplans (thermal_op.soc) and the large-die package preset."""

import json

import numpy as np
import pytest

from thermal_op.layouts import GeneratorConfig
from thermal_op.package import (
    LARGE_PACKAGE, PackageProblem, load_package_raw, sample_params, write_package_dataset,
)
from thermal_op.soc import ARCHETYPES, SocConfig, sample_soc


@pytest.mark.parametrize("arch", ARCHETYPES)
def test_archetypes_hit_density_targets(arch):
    cfg = SocConfig(resolution=32, archetype=arch)
    for s in range(20):
        rng = np.random.default_rng(s)
        meta = {}
        q = sample_soc(rng, 25e-3, cfg, meta) / 1e4          # W/cm^2
        assert q.shape == (32, 32) and np.all(np.isfinite(q)) and q.min() > 0
        assert q.max() <= cfg.max_w_cm2 * (1 + 1e-9)
        assert q.mean() <= cfg.avg_w_cm2[1] * (1 + 1e-9)
        assert meta["archetype"] == arch
        assert meta["total_power_W"] == pytest.approx(q.mean() * 2.5 ** 2, rel=1e-6)
        assert q.max() / q.mean() > 1.2                       # a floorplan, not a flat map


def test_reproducible_and_seed_dependent():
    a = sample_soc(np.random.default_rng(3), 20e-3, SocConfig(resolution=16))
    b = sample_soc(np.random.default_rng(3), 20e-3, SocConfig(resolution=16))
    c = sample_soc(np.random.default_rng(4), 20e-3, SocConfig(resolution=16))
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_real_block_patterns_texture_tiles():
    pat = [np.kron(np.eye(4), np.ones((2, 2))) * 2.0]         # mean-1 diagonal pattern
    meta = {}
    sample_soc(np.random.default_rng(0), 20e-3, SocConfig(resolution=32, archetype="gpu", real_block_p=1.0),
               meta, patterns=pat)
    assert meta["archetype"] == "gpu"


def test_large_package_geometry_is_valid():
    rng = np.random.default_rng(1)
    for _ in range(200):
        p = sample_params(rng, LARGE_PACKAGE)
        PackageProblem(q=np.ones((4, 4)), params=p)
        assert 10e-3 <= p["side"] <= 32e-3


def test_soc_dataset(tmp_path):
    write_package_dataset(tmp_path, n_packages=2, maps_per_package=2, pcfg=LARGE_PACKAGE,
                          gcfg=GeneratorConfig(resolution=16, family="soc"), seed=7, workers=1,
                          progress=False)
    raw = load_package_raw(tmp_path)
    assert raw["q"].shape == (4, 16, 16) and np.all(raw["theta"] > 0)
    info = json.loads((tmp_path / "dataset.json").read_text())
    assert info["power_config"]["family"] == "soc"
    meta = [json.loads(line) for line in open(tmp_path / "meta.jsonl")]
    assert all(m["source"] == "soc" for m in meta)
    # maps of one package share the die, so the map's die size is the package's
    assert all(abs(m["side_mm"] - m["params"]["side"] * 1e3) < 1e-9 for m in meta)

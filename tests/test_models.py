"""Operator models and the training loop (skipped when torch is not installed)."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from thermal_op.layouts import GeneratorConfig  # noqa: E402
from thermal_op.models import build_model  # noqa: E402
from thermal_op.package import write_package_dataset  # noqa: E402
from thermal_op.train import TrainConfig, evaluate, export_model, load_arrays, load_model, train  # noqa: E402


@pytest.mark.parametrize("name,kw", [("fno", {"width": 8, "modes": 4}), ("unet", {"base": 8, "depth": 3})])
def test_shapes_and_grad(name, kw):
    m = build_model(name, **kw)
    x = torch.randn(2, 11, 32, 32, requires_grad=True)
    y = m(x)
    assert y.shape == (2, 1, 32, 32)
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_train_resume_export(tmp_path):
    write_package_dataset(tmp_path / "d", n_packages=6, maps_per_package=2, gcfg=GeneratorConfig(resolution=16),
                          workers=1, progress=False)
    cfg = TrainConfig(model="fno", model_kw={"width": 8, "modes": 4}, epochs=1, batch=4, val_frac=0.34)
    run = tmp_path / "run"
    s1 = train(cfg, [tmp_path / "d"], run, device="cpu", log=lambda *a: None)
    assert s1["epoch"] == 1 and (run / "best.pt").exists()
    cfg.epochs = 2
    s2 = train(cfg, [tmp_path / "d"], run, device="cpu", log=lambda *a: None)
    assert s2["epoch"] == 2 and len(json.loads((run / "history.json").read_text())) == 2
    export_model(run / "best.pt", tmp_path / "m.pt")
    m, _ = load_model(tmp_path / "m.pt")
    met = evaluate(m, load_arrays([tmp_path / "d"]), "cpu")
    assert np.isfinite(met["mae_K"]) and met["n"] == 12

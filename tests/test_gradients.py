"""Adjoint-gradient targets (gradients.py) and the derivative-informed loss."""

import numpy as np
import torch

from thermal_op.constants import DT_REF
from thermal_op.gradients import write_gradients
from thermal_op.layouts import GeneratorConfig
from thermal_op.package import PARAM_NAMES, Q_REF, load_package_raw, make_stack, write_package_dataset
from thermal_op.stack import StackModel
from thermal_op.train import (TrainConfig, evaluate_gradients, load_arrays, model_vjps, peak_weights,
                              rand_weights, train)
from thermal_op.models import build_model


def _dataset(tmp_path, n=16):
    d = tmp_path / "ds"
    write_package_dataset(d, n_packages=3, maps_per_package=2, gcfg=GeneratorConfig(resolution=n),
                          workers=1, progress=False)
    write_gradients(d, beta=2.0, workers=1, progress=False)
    return d


def test_targets_match_finite_differences(tmp_path):
    d = _dataset(tmp_path)
    a, raw = load_arrays(d), load_package_raw(d)
    assert a.has_grad and a.beta == 2.0
    n = a.q.shape[-1]
    for i in (0, 3):
        p = dict(zip(PARAM_NAMES, map(float, raw["params"][i])))
        m = StackModel(make_stack(p), p["side"], p["side"], n, n)
        s, cell = a.scale[i], (p["side"] / n) ** 2

        def y_of(x0):        # network output of the exact solver
            return m.die_rise(x0 * Q_REF * s * cell) / (DT_REF * s)
        x0 = a.q[i].astype(np.float64)
        wp = peak_weights(torch.from_numpy(a.y[i:i + 1]), torch.from_numpy(a.scale[i:i + 1]), a.beta)[0].double().numpy()
        wr = rand_weights(a.rseed[i:i + 1], n, "cpu")[0].double().numpy()
        dirn = np.random.default_rng(i).standard_normal((n, n))
        for w, t in ((wp, a.gpeak[i]), (wr, a.grand[i])):
            fd = ((w * y_of(x0 + 1e-3 * dirn)).sum() - (w * y_of(x0 - 1e-3 * dirn)).sum()) / 2e-3
            assert abs(fd - (t * dirn).sum()) < 1e-4 * max(1.0, abs(fd))


def test_vjp_of_a_linear_model_is_exact():
    """A model that is exactly linear and scale-free gets zero gradient error."""
    class Lin(torch.nn.Module):
        def __init__(self, k):
            super().__init__()
            self.k = k

        def forward(self, x):          # y = k * Q channel
            return self.k * x[:, :1]
    qb = torch.rand(2, 8, 8) + 0.5
    qb = qb / qb.mean(dim=(1, 2), keepdim=True)
    w = torch.rand(2, 8, 8)
    pred, (g,) = model_vjps(Lin(3.0), qb, torch.zeros(2, 10), [w])
    assert torch.allclose(g, 3.0 * w, atol=1e-5)


def test_gradient_training_runs_and_reports(tmp_path):
    d = _dataset(tmp_path)
    cfg = TrainConfig(model="fno", model_kw={"width": 8, "modes": 4}, epochs=1, batch=2, grad_weight=1.0, amp=False)
    state = train(cfg, [d], tmp_path / "run", device="cpu", log=lambda *_: None)
    val = state["history"][-1]["val"]
    assert np.isfinite(val["grad_peak_rel_l2_mean"]) and -1 <= val["grad_peak_cos_mean"] <= 1
    m = build_model("fno", width=8, modes=4)
    assert "grad_rand_rel_l2_mean" in evaluate_gradients(m, load_arrays(d), "cpu")

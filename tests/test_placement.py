"""Thermal placement objective: raster, backends, gradients, legalizer, swaps."""

import numpy as np
import pytest
import torch

from thermal_op.models import build_model
from thermal_op.package import hotspot_params
from thermal_op.placement import (
    KernelThermal, OperatorThermal, PowerBlur, PowerRaster, SolverThermal, gpu_design, hpwl, legalize, net_tensors, pairwise_overlap,
    place, power_map, smooth_peak, swap_refine, wa_wirelength,
)

N = 16


def _cells(k=40, side=10e-3, seed=0):
    rng = np.random.default_rng(seed)
    t = lambda a: torch.tensor(a, dtype=torch.float64, requires_grad=True)
    x, y = t(rng.uniform(0.2, 0.8, k) * side), t(rng.uniform(0.2, 0.8, k) * side)
    w = torch.tensor(rng.uniform(0.05, 2.0, k) * side / N, dtype=torch.float64)
    h = torch.tensor(rng.uniform(0.05, 2.0, k) * side / N, dtype=torch.float64)
    p = torch.tensor(rng.uniform(0.1, 2.0, k), dtype=torch.float64)
    return x, y, w, h, p


def test_raster_conserves_power():
    side = 10e-3
    x, y, w, h, p = _cells(side=side)
    q = PowerRaster(side, N)(x, y, w, h, p)
    assert float(q.sum()) * (side / N) ** 2 == pytest.approx(float(p.sum()), rel=1e-12)


def test_solver_backend_gradient_matches_finite_differences():
    side = 10e-3
    params = hotspot_params(side=side)
    th = SolverThermal(params, N)
    R = PowerRaster(side, N)
    x, y, w, h, p = _cells(side=side)
    J = smooth_peak(th(R(x, y, w, h, p)))
    J.backward()
    scale = float(x.grad.abs().max())
    for i in range(0, 40, 7):
        e = 1e-6 * side
        with torch.no_grad():
            xp, xm = x.clone(), x.clone()
            xp[i] += e
            xm[i] -= e
            fd = (smooth_peak(th(R(xp, y, w, h, p))) - smooth_peak(th(R(xm, y, w, h, p)))) / (2 * e)
        assert float(x.grad[i]) == pytest.approx(float(fd), rel=1e-4, abs=1e-5 * scale)


def test_solver_batch_matches_call():
    side = 10e-3
    th = SolverThermal(hotspot_params(side=side), N)
    qs = torch.rand(3, N, N, dtype=torch.float64) * 1e6
    b = th.batch(qs)
    for k in range(3):
        assert torch.allclose(b[k], th(qs[k]))


def test_operator_backend_batch_and_grad():
    side = 10e-3
    net = build_model("fno", width=8, modes=4).double()
    op = OperatorThermal(net.float(), hotspot_params(side=side))
    R = PowerRaster(side, N)
    x, y, w, h, p = _cells(side=side)
    q = R(x, y, w, h, p)
    J = smooth_peak(op(q))
    J.backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    b = op.batch(torch.stack([q.detach(), 2 * q.detach()]))
    assert torch.allclose(b[0], op(q.detach()), rtol=1e-4, atol=1e-4)
    assert torch.allclose(b[1], 2 * b[0], rtol=1e-4, atol=1e-4)      # power normalization => exact scaling


def test_wa_wirelength_approaches_hpwl():
    rng = np.random.default_rng(0)
    nets = [[0, 1, 2], [2, 3], [1, 3, 4, 5]]
    wt = np.array([1.0, 2.0, 0.5])
    x, y = rng.uniform(0, 1, 6), rng.uniform(0, 1, 6)
    idx, mask, w = net_tensors(nets, wt)
    wa = float(wa_wirelength(torch.tensor(x), torch.tensor(y), idx, mask, w, gamma=1e-4))
    assert wa == pytest.approx(hpwl(x, y, nets, wt), rel=1e-3)


@pytest.fixture(scope="module")
def small_gpu():
    return gpu_design(side=12e-3, tiles=(3, 3), seed=3)


def test_legalize_removes_overlap(small_gpu):
    d = small_gpu
    rng = np.random.default_rng(0)
    x = np.where(d.fixed, d.x0, rng.uniform(0.4, 0.6, d.k) * d.side)
    y = np.where(d.fixed, d.y0, rng.uniform(0.4, 0.6, d.k) * d.side)
    xl, yl = legalize(d, x, y)
    t = lambda a: torch.tensor(a)
    assert float(pairwise_overlap(t(xl), t(yl), t(d.w), t(d.h))) < 1e-15
    assert np.all(xl - d.w / 2 >= -1e-12) and np.all(xl + d.w / 2 <= d.side + 1e-12)
    assert np.allclose(xl[d.fixed], d.x0[d.fixed]) and np.allclose(yl[d.fixed], d.y0[d.fixed])


def test_place_and_swap_refine(small_gpu):
    d = small_gpu
    ex = SolverThermal(d.params, N)
    r = place(d, ex, 5.0, n=N, iters=60, exact=ex)
    assert r.overlap_frac < 1e-12 and np.isfinite(r.peak_K)
    x, y, log = swap_refine(d, r.x, r.y, ex, n=N, max_rounds=5)
    R = PowerRaster(d.side, N)
    cost = lambda a, b: (float(smooth_peak(ex(power_map(d, torch.tensor(a), torch.tensor(b), R))))
                         + 10.0 * hpwl(a, b, d.nets, d.net_weight))
    assert cost(x, y) <= cost(r.x, r.y) - 0.02 * len(log) + 1e-9      # every accepted swap gains > 0.02 K
    t = lambda a: torch.tensor(a)
    assert float(pairwise_overlap(t(x), t(y), t(d.w), t(d.h))) < 1e-15


def test_kernel_matches_solver_and_gradient():
    pkg = hotspot_params(side=10e-3)
    ker, sol = KernelThermal(pkg, n=16), SolverThermal(pkg, n=16)
    q = torch.rand(16, 16, dtype=torch.float64) * 1e6
    out = []
    for b in (ker, sol):
        x = q.clone().requires_grad_(True)
        th = b(x)
        smooth_peak(th).backward()
        out.append((th.detach(), x.grad))
    assert torch.allclose(out[0][0], out[1][0], rtol=1e-5)
    assert torch.allclose(out[0][1], out[1][1], rtol=1e-3)
    assert torch.allclose(ker.batch(q[None])[0], out[1][0], rtol=1e-5)


def test_power_blur_control():
    pkg = hotspot_params(side=10e-3)
    q = torch.zeros(16, 16, dtype=torch.float64)
    q[0, 3] = 1.0
    assert torch.equal(PowerBlur(pkg, n=16)(q), q)
    b = PowerBlur(pkg, n=16, sigma=1e-3)(q)
    assert b.max() < 0.5 and b[0, 3] == b.max()
    flat = torch.full((16, 16), 2.0, dtype=torch.float64)
    assert torch.allclose(PowerBlur(pkg, n=16, sigma=1e-3)(flat), flat)

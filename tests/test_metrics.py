import math

import numpy as np
import pytest
import torch

from conftest import TOL, rand_field, rand_scalar
from tsnr.complex.grid import d0, d1T
from tsnr.hodge.projectors import TorusHodge
from tsnr.metrics import NAMES, MetricMeter, count_parameters, data_range, field_metrics, norm, psnr, ssim
from tsnr.operators.kspace import KSpaceMask, random_mask


def setup(shape):
    return KSpaceMask(random_mask(*shape, fraction=0.25, seed=2)).double(), TorusHodge(*shape)


def test_perfect_and_backprojection(shape, gen):
    op, hodge = setup(shape)
    x = d1T(rand_scalar(gen, *shape)) + d0(rand_scalar(gen, *shape))
    y = op(x)
    perfect = field_metrics(op, hodge, x, x, y)
    assert set(perfect) == set(NAMES)
    for k in ("nrmse", "nrmse_null", "nrmse_range", "err_g", "err_c", "err_h", "div_err", "residual"):
        assert perfect[k].max() < TOL, k
    b0 = field_metrics(op, hodge, op.pinv(y), x, y)
    assert (b0["nrmse_null"] - 1).abs().max() < TOL          # no recupera nada del espacio nulo
    assert b0["nrmse_range"].max() < TOL and b0["residual"].max() < TOL
    assert (b0["nrmse"] - norm(op.null_proj(x)) / norm(x)).abs().max() < TOL


def test_component_errors_add_up(shape, gen):
    op, hodge = setup(shape)
    x, x_hat = rand_field(gen, *shape), rand_field(gen, *shape)
    m = field_metrics(op, hodge, x_hat, x, op(x))
    assert (m["err_g"] ** 2 + m["err_c"] ** 2 + m["err_h"] ** 2 - m["nrmse"] ** 2).abs().max() < TOL
    e = x_hat - x
    assert (m["nrmse_range"] - norm(e - op.null_proj(e)) / norm(x - op.null_proj(x))).abs().max() < TOL
    assert m["residual"].min() > 1e-3                         # x_hat no respeta las medidas


def test_divergence_and_gradient_ratio(shape, gen):
    op, hodge = setup(shape)
    sol, grad = d1T(rand_scalar(gen, *shape)), d0(rand_scalar(gen, *shape))
    m_sol = field_metrics(op, hodge, sol, sol, op(sol))
    assert m_sol["div"].max() < TOL and m_sol["grad_ratio"].max() < TOL
    m_grad = field_metrics(op, hodge, grad, sol, op(sol))
    assert (m_grad["grad_ratio"] - 1).abs().max() < TOL and m_grad["div"].min() > 1e-2
    assert (m_grad["div_err"] - m_grad["div"] * norm(grad) / norm(sol)).abs().max() < TOL


def ssim_by_definition(a, b, window=11, sigma=1.5):
    """SSIM de un campo (2, H, W) escrito ventana a ventana, desde la definición."""
    C, H, W = b.shape
    R = b.max() - b.min()
    c1, c2 = (0.01 * R) ** 2, (0.03 * R) ** 2
    weights = []
    for size in (min(window, H), min(window, W)):
        g = np.exp(-(np.arange(size) - (size - 1) / 2) ** 2 / (2 * sigma ** 2))
        weights.append(g / g.sum())
    w = np.outer(*weights)
    values = []
    for c in range(C):
        for i in range(H - w.shape[0] + 1):
            for j in range(W - w.shape[1] + 1):
                pa, pb = a[c, i:i + w.shape[0], j:j + w.shape[1]], b[c, i:i + w.shape[0], j:j + w.shape[1]]
                ma, mb = (w * pa).sum(), (w * pb).sum()
                va, vb = (w * (pa - ma) ** 2).sum(), (w * (pb - mb) ** 2).sum()
                cov = (w * (pa - ma) * (pb - mb)).sum()
                values.append((2 * ma * mb + c1) * (2 * cov + c2) / ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2)))
    return float(np.mean(values))


def test_psnr_uses_the_range_of_the_true_field(shape, gen):
    x, x_hat = rand_field(gen, *shape), rand_field(gen, *shape)
    flat = x.reshape(3, -1)
    R = flat.max(1).values - flat.min(1).values
    assert (data_range(x) - R).abs().max() < TOL
    mse = (x_hat - x).pow(2).reshape(3, -1).mean(1)
    assert (psnr(x_hat, x) - 10 * torch.log10(R ** 2 / mse)).abs().max() < TOL
    assert (psnr(x + 0.1, x) - 20 * torch.log10(R / 0.1)).abs().max() < TOL    # error constante 0.1
    # no depende de la escala ni del nivel del campo, y sube 20 dB al dividir el error entre 10
    assert (psnr(5 * x_hat + 2, 5 * x + 2) - psnr(x_hat, x)).abs().max() < TOL
    assert (psnr(x + (x_hat - x) / 10, x) - psnr(x_hat, x) - 20).abs().max() < TOL
    assert psnr(x, x).min() > 200 and torch.isfinite(psnr(x, x)).all()         # exacta: satura, no es infinito


def test_ssim_matches_the_definition(shape, gen):
    x, x_hat = rand_field(gen, *shape), rand_field(gen, *shape)
    close = x + 0.2 * x_hat
    for a in (x_hat, close):
        ref = torch.tensor([ssim_by_definition(a[i].numpy(), x[i].numpy()) for i in range(3)], dtype=torch.float64)
        assert (ssim(a, x) - ref).abs().max() < TOL
    assert (ssim(x, x) - 1).abs().max() < TOL
    assert ssim(close, x).min() > ssim(x_hat, x).max() and ssim(x_hat, x).max() < 0.5
    assert (ssim(5 * close, 5 * x) - ssim(close, x)).abs().max() < TOL          # no depende de la escala
    assert ssim(close.float(), x.float()).dtype == torch.float32


def test_ssim_window_is_the_standard_one():
    """A 32 x 32, el tamaño de los datos, la ventana por defecto es la gaussiana de 11 x 11."""
    gen = torch.Generator().manual_seed(3)
    x = torch.randn(2, 2, 32, 32, generator=gen, dtype=torch.float64)
    noisy = x + 0.3 * torch.randn(2, 2, 32, 32, generator=gen, dtype=torch.float64)
    ref = torch.tensor([ssim_by_definition(noisy[i].numpy(), x[i].numpy()) for i in range(2)], dtype=torch.float64)
    assert (ssim(noisy, x) - ref).abs().max() < TOL
    smaller = torch.tensor([ssim_by_definition(noisy[i].numpy(), x[i].numpy(), window=7) for i in range(2)],
                           dtype=torch.float64)
    assert (ssim(noisy, x, window=7) - smaller).abs().max() < TOL and (ssim(noisy, x) - smaller).abs().min() > 1e-4


def test_field_metrics_report_psnr_and_ssim(shape, gen):
    op, hodge = setup(shape)
    x, x_hat = rand_field(gen, *shape), rand_field(gen, *shape)
    m = field_metrics(op, hodge, x_hat, x, op(x))
    assert torch.equal(m["psnr"], psnr(x_hat, x)) and torch.equal(m["ssim"], ssim(x_hat, x))
    # el PSNR es el NRMSE en otra escala: 20 log10(R sqrt(n) / (|x| nrmse)), con n = 2 H W entradas
    n = 2 * shape[0] * shape[1]
    assert (m["psnr"] - 20 * torch.log10(data_range(x) * math.sqrt(n) / (norm(x) * m["nrmse"]))).abs().max() < TOL
    better = field_metrics(op, hodge, x + 0.1 * (x_hat - x), x, op(x))
    assert (better["psnr"] > m["psnr"]).all() and (better["ssim"] > m["ssim"]).all()


def test_meter_and_parameter_count():
    meter = MetricMeter()
    meter.update({"a": torch.tensor([1.0, 3.0]), "b": torch.tensor([0.0, 0.0])})
    meter.update({"a": torch.tensor([5.0]), "b": torch.tensor([3.0])})
    assert meter.count == 3 and meter.mean() == {"a": 3.0, "b": 1.0}
    assert count_parameters(torch.nn.Linear(3, 2)) == 8

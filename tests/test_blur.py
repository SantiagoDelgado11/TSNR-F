"""Desenfoque gaussiano de GSNR: contra la matriz densa por bucles y sus propiedades."""
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from conftest import TOL, dense_apply, dense_operator, rand_field
from oracle import gsnr_ops
from tsnr.hodge.projectors import MODES, TorusHodge
from tsnr.metrics import norm
from tsnr.operators.base import LinearOperator
from tsnr.operators.blur import GaussianBlur, gaussian_kernel, kernel_symbol

SIGMA, RCOND = 1.0, 0.05
GSNR_DIR = os.environ.get("GSNR_DIR", "")       # carpeta del código de GSNR, con sus matrices .pt


@pytest.fixture
def op(shape):
    return GaussianBlur(shape, SIGMA, RCOND)


@pytest.fixture
def dense(shape):
    return gsnr_ops.per_component(gsnr_ops.blur_matrix(*shape, SIGMA))


def test_kernel_is_the_one_of_gsnr():
    for sigma, side in ((0.5, 5), (1.0, 9), (2.0, 15)):
        k = gaussian_kernel(sigma)
        assert k.shape == (side, side) and abs(float(k.sum()) - 1) < 1e-14
        assert np.abs(k.numpy() - gsnr_ops.gaussian_kernel(sigma)).max() < 1e-15
        assert torch.equal(k, k.T) and torch.equal(k, k.flip(0, 1))
    with pytest.raises(ValueError):
        gaussian_kernel(0.0)


def test_symbol_is_real_even_and_one_at_dc(shape):
    h = kernel_symbol(gaussian_kernel(SIGMA), *shape)
    assert h.imag.abs().max() < 1e-14
    assert abs(float(h[0, 0].real) - 1) < 1e-14                 # el núcleo suma 1
    assert h.real.min() > 0 and h.real.max() <= 1 + 1e-14


def test_forward_matches_dense(shape, gen, op, dense):
    assert np.abs(dense_operator(op, *shape).numpy() - dense).max() < TOL
    x = rand_field(gen, *shape)
    assert (op(x) - dense_apply(dense, x)).abs().max() < TOL


def test_forward_matches_the_matrix_saved_by_gsnr():
    """Con GSNR_DIR apuntando al código de GSNR: su `Deblur_A_matrix_32_sigma_1.pt`."""
    path = Path(GSNR_DIR) / "Deblur_A_matrix_32_sigma_1.pt"
    if not GSNR_DIR or not path.is_file():
        pytest.skip("sin GSNR_DIR (carpeta con las matrices de GSNR)")
    A = torch.load(path, map_location="cpu", weights_only=True).double()
    basis = torch.eye(1024, dtype=torch.float64).reshape(1024, 1, 32, 32)
    M = GaussianBlur((32, 32), 1.0)(basis).reshape(1024, 1024).T
    assert (M - A).abs().max() < 1e-6                           # la matriz de GSNR está en float32


def test_is_symmetric(shape, gen, op):
    x, y = rand_field(gen, *shape), rand_field(gen, *shape)
    assert abs((op(x) * y).sum() - (x * op.adjoint(y)).sum()) < TOL
    assert (op.adjoint(y) - op(y)).abs().max() == 0


def test_cut_is_away_from_every_singular_value(op):
    """El corte no cae sobre un valor singular: la comparación con numpy es estable."""
    s = op.symbol.abs().flatten()
    assert ((s / s.max() - RCOND).abs() > 1e-6).all()


def test_pinv_matches_dense_truncated_svd(shape, gen, op, dense):
    y = rand_field(gen, *shape)
    Ap = np.linalg.pinv(dense, rcond=RCOND)
    assert (op.pinv(y) - dense_apply(Ap, y)).abs().max() < TOL


def test_null_proj_matches_dense(shape, gen, op, dense):
    x = rand_field(gen, *shape)
    assert (op.null_proj(x) - dense_apply(gsnr_ops.null_projector(dense, RCOND), x)).abs().max() < TOL
    assert (op.null_proj(x) - LinearOperator.null_proj(op, x)).abs().max() < TOL


def test_null_proj_is_a_real_orthogonal_projector(shape, gen, op):
    x, z = rand_field(gen, *shape), rand_field(gen, *shape)
    p = op.null_proj(x)
    assert not p.is_complex() and (op.null_proj(p) - p).abs().max() < TOL
    assert abs((p * z).sum() - (x * op.null_proj(z)).sum()) < TOL
    raw = torch.fft.ifft2((1 - op.measured) * torch.fft.fft2(x))
    assert raw.imag.abs().max() < TOL                           # la máscara es par
    assert (op.pinv(op(x)) + p - x).abs().max() < TOL           # A^+ A + P_N = I


def test_null_space_is_only_approximate(shape, gen, op):
    """SVD truncada: A P_N no es 0, pero queda por debajo del corte."""
    x = rand_field(gen, *shape)
    p = op.null_proj(x)
    ratio = norm(op(p)) / norm(p)
    assert (ratio < RCOND).all() and (ratio > 1e-4).all()
    y = op(x)
    assert (op.pinv(op(op.pinv(y))) - op.pinv(y)).abs().max() < TOL      # A^+ A A^+ = A^+
    # A^+ y no reproduce las medidas: le falta A P_N x, acotado por rcond |P_N x| (no por rcond |y|)
    assert (y - op(op.pinv(y)) - op(p)).abs().max() < TOL
    assert (norm(y - op(op.pinv(y))) < RCOND * norm(p)).all()
    # y cualquier corrección dentro de "ker A" mueve las medidas menos que el corte
    z = op.null_proj(rand_field(gen, *shape))
    assert (norm(op(op.pinv(y) + z) - op(op.pinv(y))) < RCOND * norm(z)).all()


def test_constants_are_measured(shape, op):
    c = torch.ones(1, 2, *shape, dtype=torch.float64) * torch.tensor([2.0, -3.0]).reshape(1, 2, 1, 1)
    assert (op(c) - c).abs().max() < TOL and op.null_proj(c).abs().max() < TOL
    assert op.measured[0, 0] == 1


@pytest.mark.parametrize("j", MODES)
def test_commutes_with_hodge(shape, gen, op, j):
    """La misma máscara de Fourier en las dos componentes: caso compatible."""
    hodge, u = TorusHodge(*shape), rand_field(gen, *shape)
    assert (op.null_proj(hodge.project(j, u)) - hodge.project(j, op.null_proj(u))).abs().max() < TOL
    assert (op(hodge.project(j, u)) - hodge.project(j, op(u))).abs().max() < TOL
    assert op.compatible


def test_without_cut_there_is_no_null_space(gen):
    op = GaussianBlur((16, 16), SIGMA, rcond=0.0)
    x = rand_field(gen, 16, 16)
    assert op.measured_fraction == 1 and op.null_proj(x).abs().max() == 0
    assert (op.pinv(op(x)) - x).abs().max() < 1e-8              # A es invertible, mal condicionada


def test_measured_fraction_shrinks_with_cut_and_width():
    f = lambda sigma, rcond: GaussianBlur((32, 32), sigma, rcond).measured_fraction
    assert abs(f(1.0, 0.05) - 0.4775) < 1e-3                    # 489 de 1024 frecuencias
    assert f(1.0, 0.01) > f(1.0, 0.05) > f(1.0, 0.2)
    assert f(1.0, 0.05) > f(2.0, 0.05) > f(3.0, 0.05)
    op = GaussianBlur((32, 32), 1.0, 0.05)
    assert op.measured.sum() == round(op.measured_fraction * 1024) and op.shape == (32, 32)


def test_it_blurs(gen):
    op = GaussianBlur((16, 16), SIGMA)
    i = torch.arange(16)
    board = ((i[:, None] + i[None, :]) % 2 * 2.0 - 1).expand(1, 2, 16, 16).double()
    assert op(board).abs().max() < 1e-3                         # la frecuencia más alta casi desaparece
    x = rand_field(gen, 16, 16)
    assert (norm(op(x)) < norm(x)).all()
    assert op(x.float()).dtype == torch.float32


def test_rejects_bad_arguments(gen):
    for kw in ({"sigma": 0.0}, {"sigma": -1.0}, {"rcond": 1.0}, {"rcond": -0.1}):
        with pytest.raises(ValueError):
            GaussianBlur((16, 16), **kw)
    with pytest.raises(ValueError):
        GaussianBlur((16, 16))(rand_field(gen, 8, 12))

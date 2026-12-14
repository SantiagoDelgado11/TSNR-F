"""Compressed sensing con Hadamard (GSNR): contra la matriz de Sylvester y sus propiedades."""
import math

import numpy as np
import pytest
import torch

from conftest import TOL, dense_apply, dense_operator, rand_field
from oracle import gsnr_ops
from tsnr.hodge.projectors import TorusHodge
from tsnr.operators.base import LinearOperator
from tsnr.operators.hadamard import HadamardCS, fwht

RATIO = 0.1


@pytest.fixture(params=[(16, 16), (8, 16)], ids=lambda s: f"{s[0]}x{s[1]}")
def shape(request):
    return request.param


@pytest.fixture
def op(shape):
    return HadamardCS(shape, RATIO)


@pytest.fixture
def dense(shape, op):
    n = shape[0] * shape[1]
    return gsnr_ops.per_component(gsnr_ops.hadamard(n)[:op.m] / math.sqrt(n))


def test_fwht_is_the_sylvester_matrix(gen):
    for n in (1, 2, 4, 16, 64):
        x = torch.randn(3, 2, n, generator=gen, dtype=torch.float64)
        ref = x @ torch.from_numpy(gsnr_ops.hadamard(n)).T
        assert (fwht(x) - ref).abs().max() < TOL
        assert (fwht(fwht(x)) - n * x).abs().max() < TOL         # H_n^2 = n I
    with pytest.raises(ValueError):
        fwht(torch.zeros(12))


def test_measures_the_first_rows(shape, op):
    n = shape[0] * shape[1]
    assert op.m == round(RATIO * n) and op.n == n and op.fraction == op.m / n
    assert HadamardCS((32, 32), 0.1).m == 102                   # el 10 % de GSNR a 32 x 32


def test_forward_matches_dense(shape, gen, op, dense):
    assert np.abs(dense_operator(op, *shape).numpy() - dense).max() < TOL
    x = rand_field(gen, *shape)
    assert op(x).shape == (3, 2, op.m)
    assert (op(x).reshape(3, -1) - x.reshape(3, -1) @ torch.from_numpy(dense).T).abs().max() < TOL


def test_adjoint_and_orthonormal_rows(shape, gen, op):
    x = rand_field(gen, *shape)
    y = torch.randn(3, 2, op.m, generator=gen, dtype=torch.float64)
    assert abs((op(x) * y).sum() - (x * op.adjoint(y)).sum()) < TOL
    assert (op(op.adjoint(y)) - y).abs().max() < TOL            # A A^T = I


def test_pinv_matches_dense(shape, gen, op, dense):
    y = torch.randn(3, 2, op.m, generator=gen, dtype=torch.float64)
    Ap = torch.from_numpy(np.linalg.pinv(dense, rcond=gsnr_ops.RCOND))
    assert (op.pinv(y).reshape(3, -1) - y.reshape(3, -1) @ Ap.T).abs().max() < TOL


def test_null_proj_matches_dense(shape, gen, op, dense):
    x = rand_field(gen, *shape)
    assert (op.null_proj(x) - dense_apply(gsnr_ops.null_projector(dense), x)).abs().max() < TOL
    assert (op.null_proj(x) - LinearOperator.null_proj(op, x)).abs().max() < TOL


def test_null_proj_is_an_orthogonal_projector(shape, gen, op):
    x, z = rand_field(gen, *shape), rand_field(gen, *shape)
    p = op.null_proj(x)
    assert (op.null_proj(p) - p).abs().max() < TOL and op(p).abs().max() < TOL
    assert abs((p * z).sum() - (x * op.null_proj(z)).sum()) < TOL
    assert (x - op.null_proj(x) - op.pinv(op(x))).abs().max() < TOL
    before = x.clone()
    op.null_proj(x)
    assert torch.equal(x, before)                               # no toca su entrada


def commutator(op, shape, gen, j="g"):
    hodge, u = TorusHodge(*shape), rand_field(gen, *shape)
    return float((op.null_proj(hodge.project(j, u)) - hodge.project(j, op.null_proj(u))).abs().max())


def test_constants_are_measured(shape, op):
    c = torch.ones(1, 2, *shape, dtype=torch.float64)
    assert op.null_proj(c).abs().max() < TOL                    # la primera fila es constante


def test_hodge_commutes_only_while_the_rows_vary_along_one_axis(gen):
    """Las W primeras filas de Sylvester solo dependen de la columna: ahí P_N y Hodge conmutan.

    En cuanto m > W entran filas que mezclan los dos ejes y el operador deja
    de ser compatible; es el caso de GSNR (10 % a 32 x 32: m = 102 > 32).
    """
    for shape, fraction in (((8, 16), 0.1), ((16, 16), 16 / 256)):
        op = HadamardCS(shape, fraction)
        assert op.m <= shape[1]
        for j in ("g", "c", "h"):
            assert commutator(op, shape, gen, j) < TOL
    for shape, fraction in (((16, 16), 0.1), ((32, 32), 0.1)):
        op = HadamardCS(shape, fraction)
        assert op.m > shape[1] and commutator(op, shape, gen) > 1e-3


def test_rejects_bad_arguments(gen):
    with pytest.raises(ValueError):
        HadamardCS((8, 12))                                     # 96 no es potencia de 2
    for fraction in (0.0, 1.0, -0.5):
        with pytest.raises(ValueError):
            HadamardCS((16, 16), fraction)
    with pytest.raises(ValueError):
        HadamardCS((16, 16))(rand_field(gen, 8, 16))

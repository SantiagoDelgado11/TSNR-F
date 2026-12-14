import numpy as np
import pytest
import torch

from conftest import TOL, dense_apply, rand_field
from oracle import tsnr_toy
from tsnr.hodge.projectors import MODES, TorusHodge
from tsnr.operators.base import LinearOperator
from tsnr.operators.kspace import KSpaceMask, hermitian_flip, random_mask, variable_density_mask


@pytest.fixture
def op(shape):
    return KSpaceMask(random_mask(*shape, fraction=0.25, seed=7))


def rand_meas(gen, B, H, W):
    re = torch.randn(B, 2, H, W, generator=gen, dtype=torch.float64)
    im = torch.randn(B, 2, H, W, generator=gen, dtype=torch.float64)
    return torch.complex(re, im)


def test_random_mask_properties(shape):
    H, W = shape
    for seed in range(5):
        m = random_mask(H, W, fraction=0.25, seed=seed)
        assert torch.equal(m, hermitian_flip(m))
        assert m[0, 0] == 1
        for ky in (-2, -1, 0, 1):          # centro 4x4 completo
            for kx in (-2, -1, 0, 1):
                assert m[ky % H, kx % W] == 1
        assert 0 <= m.sum() - round(0.25 * H * W) <= 1


def test_rejects_bad_masks():
    m = random_mask(16, 16, 0.25)
    bad = m.clone()
    bad[3, 5], bad[-3, -5] = 1.0, 0.0
    with pytest.raises(ValueError):
        KSpaceMask(bad)
    no_dc = m.clone()
    no_dc[0, 0] = 0.0
    with pytest.raises(ValueError):
        KSpaceMask(no_dc)


def test_adjoint(shape, gen, op):
    x, y = rand_field(gen, *shape), rand_meas(gen, 3, *shape)
    lhs = (op.forward(x).conj() * y).sum().real   # <Ax, y> en R^(2n)
    rhs = (x * op.adjoint(y)).sum()
    assert abs(lhs - rhs) < TOL


def test_forward_matches_dense(shape, gen, op):
    x = rand_field(gen, *shape)
    A = torch.from_numpy(tsnr_toy.kspace_matrix(op.mask.numpy().astype(float)))
    ref = (x.reshape(3, -1).to(A.dtype) @ A.T).reshape(3, 2, *shape)
    assert (op.forward(x) - ref).abs().max() < TOL


def test_pinv_matches_dense(shape, gen, op):
    """pinv = adjoint de verdad: coincide con la pseudoinversa densa."""
    y = rand_meas(gen, 3, *shape)
    Ar = tsnr_toy.realify(tsnr_toy.kspace_matrix(op.mask.numpy().astype(float)))
    Ap = torch.from_numpy(np.linalg.pinv(Ar, rcond=tsnr_toy.RCOND))
    yr = torch.cat([y.real.reshape(3, -1), y.imag.reshape(3, -1)], dim=1)
    ref = (yr @ Ap.T).reshape(3, 2, *shape)
    assert (op.pinv(y) - ref).abs().max() < TOL


def test_null_proj_matches_dense(shape, gen, op):
    x = rand_field(gen, *shape)
    G = tsnr_toy.kspace_gram(op.mask.numpy().astype(float))
    PN = np.eye(G.shape[0]) - G
    assert (op.null_proj(x) - dense_apply(PN, x)).abs().max() < TOL


def test_null_proj_matches_definition(shape, gen, op):
    x = rand_field(gen, *shape)
    assert (op.null_proj(x) - LinearOperator.null_proj(op, x)).abs().max() < TOL


def test_null_proj_real(shape, gen, op):
    """Sin el .real: la parte imaginaria ya es cero por la simetría hermítica."""
    x = rand_field(gen, *shape)
    z = torch.fft.ifft2((1 - op.mask) * torch.fft.fft2(x, norm="ortho"), norm="ortho")
    assert z.imag.abs().max() < TOL
    assert not op.null_proj(x).is_complex()


def test_null_proj_idempotent_and_annihilated(shape, gen, op):
    x = rand_field(gen, *shape)
    p = op.null_proj(x)
    assert (op.null_proj(p) - p).abs().max() < TOL
    assert op.forward(p).abs().max() < TOL          # A P_N = 0
    y = op.forward(x)
    assert (op.forward(op.pinv(y)) - y).abs().max() < TOL  # A A^+ y = y en ran(A)


@pytest.mark.parametrize("j", MODES)
def test_commutes_with_hodge(shape, gen, op, j):
    hodge, u = TorusHodge(*shape), rand_field(gen, *shape)
    a = op.null_proj(hodge.project(j, u))
    b = hodge.project(j, op.null_proj(u))
    assert (a - b).abs().max() < TOL


def test_variable_density_mask_properties():
    H = W = 32
    m = variable_density_mask(H, W, 0.25, seed=3)
    assert set(m.unique().tolist()) == {0.0, 1.0}
    assert torch.equal(m, hermitian_flip(m)) and m[0, 0] == 1
    assert abs(int(m.sum()) - 0.25 * H * W) <= 1
    ky = (torch.fft.fftfreq(H) * H).abs()[:, None]
    kx = (torch.fft.fftfreq(W) * W).abs()[None, :]
    assert m[(ky <= 2) & (kx <= 2)].all()                       # centro siempre medido
    r = (kx ** 2 + ky ** 2).sqrt()
    low, high = m[(r > 3) & (r <= 8)].mean(), m[r > 12].mean()
    assert low > 3 * high                                       # más denso en las frecuencias bajas
    uniform = random_mask(H, W, 0.25, seed=3)
    assert abs(uniform[(r > 3) & (r <= 8)].mean() - uniform[r > 12].mean()) < 0.15
    assert not torch.equal(m, variable_density_mask(H, W, 0.25, seed=4))
    KSpaceMask(m)                                               # válida como operador

import numpy as np
import pytest
import torch

from conftest import TOL, dense_apply, rand_field
from oracle import tsnr_toy
from tsnr.hodge.projectors import TorusHodge
from tsnr.operators.kspace import KSpaceMask, random_mask
from tsnr.spectral.chebyshev import cheb_apply, cheb_coeffs

K = 40
TAU = 1.0


def h_heat(lam):          # h(l) = 1 - exp(-tau l), con h(0) = 0
    return 1.0 - torch.exp(-TAU * lam)


def h_exp(lam):           # h(0) != 0: hace visible el envoltorio con P_N
    return torch.exp(-TAU * lam)


def dense_T(shape, op):
    L = tsnr_toy.hodge_laplacian(*shape)
    PN = np.eye(L.shape[0]) - tsnr_toy.kspace_gram(op.mask.numpy().astype(float))
    T = PN @ L @ PN
    return 0.5 * (T + T.T), PN


def dense_fun(T, h):
    lam, V = np.linalg.eigh(T)
    return (V * h(torch.from_numpy(lam)).numpy()) @ V.T


@pytest.fixture
def setup(shape):
    op = KSpaceMask(random_mask(*shape, fraction=0.25, seed=7))
    hodge = TorusHodge(*shape)

    def T(v):
        return op.null_proj(hodge.laplacian(op.null_proj(v)))

    return op, T


def test_scalar_approximation():
    lam = torch.linspace(0, 8, 501, dtype=torch.float64)
    approx = cheb_apply(lambda v: lam * v, torch.ones_like(lam), cheb_coeffs(h_heat, K))
    assert (approx - h_heat(lam)).abs().max() < TOL


@pytest.mark.parametrize("h", [h_heat, h_exp], ids=["1-exp", "exp"])
def test_matches_dense_eigendecomposition(shape, gen, setup, h):
    op, T = setup
    x = rand_field(gen, *shape)
    Td, _ = dense_T(shape, op)
    out = cheb_apply(T, x, cheb_coeffs(h, K))
    assert (out - dense_apply(dense_fun(Td, h), x)).abs().max() < TOL


def test_wrapped_with_null_proj(shape, gen, setup):
    """P_N h(T) P_N: lo que usa la regularización, con h(0) != 0."""
    op, T = setup
    x = rand_field(gen, *shape)
    Td, PN = dense_T(shape, op)
    out = op.null_proj(cheb_apply(T, op.null_proj(x), cheb_coeffs(h_exp, K)))
    ref = dense_apply(PN @ dense_fun(Td, h_exp) @ PN, x)
    assert (out - ref).abs().max() < TOL
    assert op.forward(out).abs().max() < TOL


def test_other_interval(gen):
    lam = torch.linspace(1, 5, 101, dtype=torch.float64)
    c = cheb_coeffs(h_exp, K, lmin=1.0, lmax=5.0)
    approx = cheb_apply(lambda v: lam * v, torch.ones_like(lam), c, lmin=1.0, lmax=5.0)
    assert (approx - h_exp(lam)).abs().max() < TOL

import torch

from conftest import TOL, rand_field, rand_scalar
from oracle import tsnr_toy
from tsnr.complex.grid import d0, d0T, d1, d1T


def test_d1_d0_is_zero(shape, gen):
    phi = rand_scalar(gen, *shape)
    assert d1(d0(phi)).abs().max() < TOL


def test_d0T_d1T_is_zero(shape, gen):
    w = rand_scalar(gen, *shape)
    assert d0T(d1T(w)).abs().max() < TOL


def test_d0_adjoint(shape, gen):
    phi, u = rand_scalar(gen, *shape), rand_field(gen, *shape)
    assert abs((d0(phi) * u).sum() - (phi * d0T(u)).sum()) < TOL


def test_d1_adjoint(shape, gen):
    w, u = rand_scalar(gen, *shape), rand_field(gen, *shape)
    assert abs((d1(u) * w).sum() - (u * d1T(w)).sum()) < TOL


def test_match_dense_incidence(shape, gen):
    H, W = shape
    D0, D1 = (torch.from_numpy(M) for M in tsnr_toy.incidence(H, W))
    phi, u = rand_scalar(gen, H, W), rand_field(gen, H, W)
    B = u.shape[0]
    uf, pf = u.reshape(B, -1), phi.reshape(B, -1)
    assert (d0(phi).reshape(B, -1) - pf @ D0.T).abs().max() < TOL
    assert (d0T(u).reshape(B, -1) - uf @ D0).abs().max() < TOL
    assert (d1(u).reshape(B, -1) - uf @ D1.T).abs().max() < TOL
    assert (d1T(phi).reshape(B, -1) - pf @ D1).abs().max() < TOL

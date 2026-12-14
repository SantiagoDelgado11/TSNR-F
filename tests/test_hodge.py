import itertools

import numpy as np
import pytest
import torch

from conftest import TOL, dense_apply, rand_field, rand_scalar
from oracle import tsnr_toy
from tsnr.complex.grid import d0, d0T, d1, d1T
from tsnr.hodge.projectors import MODES, TorusHodge


@pytest.mark.parametrize("j", MODES)
def test_idempotent(shape, gen, j):
    hodge, u = TorusHodge(*shape), rand_field(gen, *shape)
    p = hodge.project(j, u)
    assert (hodge.project(j, p) - p).abs().max() < TOL


def test_sum_to_identity(shape, gen):
    hodge, u = TorusHodge(*shape), rand_field(gen, *shape)
    assert (sum(hodge.project(j, u) for j in MODES) - u).abs().max() < TOL


def test_split_matches_project(shape, gen):
    hodge, u = TorusHodge(*shape), rand_field(gen, *shape)
    parts = hodge.split(u)
    for j in MODES:
        assert (parts[j] - hodge.project(j, u)).abs().max() < TOL


@pytest.mark.parametrize("j,k", list(itertools.combinations(MODES, 2)))
def test_mutually_orthogonal(shape, gen, j, k):
    hodge = TorusHodge(*shape)
    u, v = rand_field(gen, *shape), rand_field(gen, *shape)
    assert abs((hodge.project(j, u) * hodge.project(k, v)).sum()) < TOL
    assert hodge.project(j, hodge.project(k, u)).abs().max() < TOL


@pytest.mark.parametrize("j", MODES)
def test_self_adjoint(shape, gen, j):
    hodge = TorusHodge(*shape)
    u, v = rand_field(gen, *shape), rand_field(gen, *shape)
    assert abs((hodge.project(j, u) * v).sum() - (u * hodge.project(j, v)).sum()) < TOL


def test_subspaces(shape, gen):
    """Pi_g fija gradientes, Pi_c fija rotacionales, y cada parte está donde debe."""
    hodge = TorusHodge(*shape)
    grad, curl = d0(rand_scalar(gen, *shape)), d1T(rand_scalar(gen, *shape))
    assert (hodge.project("g", grad) - grad).abs().max() < TOL
    assert (hodge.project("c", curl) - curl).abs().max() < TOL
    parts = hodge.split(rand_field(gen, *shape))
    assert d1(parts["g"]).abs().max() < TOL       # gradiente: sin rotacional
    assert d0T(parts["c"]).abs().max() < TOL      # rotacional: sin divergencia
    assert d1(parts["h"]).abs().max() < TOL       # armónico: sin ninguno
    assert d0T(parts["h"]).abs().max() < TOL
    assert hodge.laplacian(parts["h"]).abs().max() < TOL


@pytest.mark.parametrize("j", MODES)
def test_project_matches_dense(shape, gen, j):
    hodge, u = TorusHodge(*shape), rand_field(gen, *shape)
    P = tsnr_toy.hodge_projectors(*shape)[j]
    assert (hodge.project(j, u) - dense_apply(P, u)).abs().max() < TOL


def test_laplacian_matches_dense(shape, gen):
    hodge, u = TorusHodge(*shape), rand_field(gen, *shape)
    L = tsnr_toy.hodge_laplacian(*shape)
    assert (hodge.laplacian(u) - dense_apply(L, u)).abs().max() < TOL


def test_laplacian_is_lam_in_fourier(shape, gen):
    hodge, u = TorusHodge(*shape), rand_field(gen, *shape)
    lhs = torch.fft.fft2(hodge.laplacian(u))
    assert (lhs - hodge.lam * torch.fft.fft2(u)).abs().max() < TOL
    assert hodge.lam.max() <= 8.0 + TOL  # el intervalo de Chebyshev [0, 8] es válido


def test_dense_reference_is_consistent(shape):
    """Sanidad de la propia referencia: beta_1 = 2 y Pi_g + Pi_c + Pi_h = I."""
    P = tsnr_toy.hodge_projectors(*shape)
    n = 2 * shape[0] * shape[1]
    assert round(np.trace(P["h"])) == 2
    assert np.abs(P["g"] + P["c"] + P["h"] - np.eye(n)).max() < TOL


def test_potentials_rebuild_the_exact_parts(shape, gen):
    """u = d0(phi) + d1T(psi) + constante  ->  phi y psi, salvo su media."""
    hodge = TorusHodge(*shape)
    phi, psi = rand_scalar(gen, *shape), rand_scalar(gen, *shape)
    u = d0(phi) + d1T(psi) + 0.3
    p, q = hodge.potentials(u)
    centre = lambda s: s - s.mean(dim=(-2, -1), keepdim=True)
    assert (p - centre(phi)).abs().max() < TOL and (q - centre(psi)).abs().max() < TOL
    assert (d0(p) - hodge.project("g", u)).abs().max() < TOL
    assert (d1T(q) - hodge.project("c", u)).abs().max() < TOL
    assert (d0(p) + d1T(q) + hodge.project("h", u) - u).abs().max() < TOL
    assert hodge.potentials(u.float())[0].dtype == torch.float32


def test_float32_runs(gen):
    hodge = TorusHodge(16, 16)
    u = rand_field(gen, 16, 16).float()
    parts = hodge.split(u)
    assert all(p.dtype == torch.float32 for p in parts.values())
    assert (sum(parts.values()) - u).abs().max() < 1e-5

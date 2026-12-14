import numpy as np
import pytest
import torch

from conftest import TOL, dense_apply, rand_field, rand_scalar
from oracle import tsnr_toy
from tsnr.complex.grid import d0, d1T
from tsnr.hodge.projectors import TorusHodge
from tsnr.operators.kspace import KSpaceMask, random_mask
from tsnr.spectral.nullmodes import SmoothNullModes

MODE_SETS = [("c",), ("g",), ("g", "c")]
PS = [0.1, 0.5, 1.0]


@pytest.fixture
def mask(shape):
    return random_mask(*shape, fraction=0.25, seed=7)


def dense_projector(shape, mask, modes, tau):
    """Proyector sobre los autovectores de T_J con autovalor en (0, tau]."""
    L = tsnr_toy.hodge_laplacian(*shape)
    PN = np.eye(L.shape[0]) - tsnr_toy.kspace_gram(mask.numpy().astype(float))
    P = tsnr_toy.hodge_projectors(*shape)
    PJ = sum(P[j] for j in modes)
    T = PN @ PJ @ L @ PJ @ PN
    lam, V = np.linalg.eigh(0.5 * (T + T.T))
    Vs = V[:, (lam > 1e-9) & (lam <= tau * (1 + 1e-6))]
    return Vs @ Vs.T


@pytest.mark.parametrize("modes", MODE_SETS, ids="".join)
@pytest.mark.parametrize("p", PS)
def test_project_matches_dense_eigendecomposition(shape, gen, mask, modes, p):
    S, x = SmoothNullModes(mask, p, modes), rand_field(gen, *shape)
    P = dense_projector(shape, mask, modes, S.tau)
    assert (S.project(x) - dense_apply(P, x)).abs().max() < TOL
    assert S.rank == round(np.trace(P))


@pytest.mark.parametrize("p", PS)
def test_selects_smoothest_null_modes(shape, mask, p):
    S = SmoothNullModes(mask, p)
    sel, null = S.sel.bool(), mask == 0
    lam = TorusHodge(*shape).lam
    assert not (sel & ~null).any()
    assert S.n_null == int(null.sum()) and S.n_sel == int(sel.sum())
    target = max(1, round(p * S.n_null))
    assert 0 <= S.n_sel - target < 8          # solo sobran empates de lam
    if (null & ~sel).any():
        assert lam[sel].max() < lam[null & ~sel].min()
    assert torch.equal(sel, sel.flip(-2, -1).roll((1, 1), (-2, -1)))  # hermítica


@pytest.mark.parametrize("modes", MODE_SETS, ids="".join)
def test_adjoint(shape, gen, mask, modes):
    S, x = SmoothNullModes(mask, 0.5, modes), rand_field(gen, *shape)
    c = torch.complex(*(torch.randn(3, len(modes), *shape, generator=gen, dtype=torch.float64)
                        for _ in range(2)))
    lhs = (S(x).conj() * c).sum().real
    assert abs(lhs - (x * S.adjoint(c)).sum()) < TOL


@pytest.mark.parametrize("modes", MODE_SETS, ids="".join)
def test_orthonormal_rows(shape, gen, mask, modes):
    """S S^T = I sobre los coeficientes, y ||S x|| = ||S^T S x||."""
    S, x = SmoothNullModes(mask, 0.5, modes), rand_field(gen, *shape)
    c = S(x)
    assert (S(S.adjoint(c)) - c).abs().max() < TOL
    assert (S.energy(c) - S.project(x).pow(2).sum(dim=(1, 2, 3))).abs().max() < TOL
    assert (S.pinv(c) - S.adjoint(c)).abs().max() == 0


@pytest.mark.parametrize("modes", MODE_SETS, ids="".join)
def test_projector_properties(shape, gen, mask, modes):
    S, op = SmoothNullModes(mask, 0.5, modes), KSpaceMask(mask)
    x, z = rand_field(gen, *shape), rand_field(gen, *shape)
    px = S.project(x)
    assert (S.project(px) - px).abs().max() < TOL
    assert abs((px * z).sum() - (x * S.project(z)).sum()) < TOL
    assert op.forward(px).abs().max() < TOL                 # contenido en N(A)
    assert (op.null_proj(px) - px).abs().max() < TOL


def test_lives_in_its_hodge_component(shape, gen, mask):
    hodge, x = TorusHodge(*shape), rand_field(gen, *shape)
    for j, other in (("c", "g"), ("g", "c")):
        px = SmoothNullModes(mask, 0.5, (j,)).project(x)
        assert (hodge.project(j, px) - px).abs().max() < TOL
        assert hodge.project(other, px).abs().max() < TOL
        assert hodge.project("h", px).abs().max() < TOL


def test_sees_only_its_component(shape, gen, mask):
    """Un campo solenoidal no tiene coeficientes gradiente, y viceversa."""
    curl, grad = d1T(rand_scalar(gen, *shape)), d0(rand_scalar(gen, *shape))
    Sg, Sc = SmoothNullModes(mask, 1.0, ("g",)), SmoothNullModes(mask, 1.0, ("c",))
    assert Sg(curl).abs().max() < TOL and Sc(grad).abs().max() < TOL
    assert Sc(curl).abs().max() > 1e-3 and Sg(grad).abs().max() > 1e-3


def test_full_basis_is_null_projector(shape, gen, mask):
    S, op = SmoothNullModes(mask, 1.0, ("g", "c")), KSpaceMask(mask)
    x = rand_field(gen, *shape)
    assert S.p_eff == 1 and S.rank == 2 * S.n_null
    assert (S.project(x) - op.null_proj(x)).abs().max() < TOL


def test_components_add_up(shape, gen, mask):
    x = rand_field(gen, *shape)
    both = SmoothNullModes(mask, 0.5, ("g", "c"))
    parts = sum(SmoothNullModes(mask, 0.5, (j,)).project(x) for j in ("g", "c"))
    assert (both.project(x) - parts).abs().max() < TOL
    assert (both(x)[:, 0] - SmoothNullModes(mask, 0.5, ("g",))(x)[:, 0]).abs().max() < TOL


def test_mse_is_mean_squared_coefficient_error(shape, gen, mask):
    S = SmoothNullModes(mask, 0.5, ("g", "c"))
    x, xh = rand_field(gen, *shape), rand_field(gen, *shape)
    ref = S.project(xh - x).pow(2).sum() / (x.shape[0] * S.rank)
    assert abs(S.mse(xh, x) - ref) < TOL
    assert S.mse(x + KSpaceMask(mask).pinv(KSpaceMask(mask)(xh)), x) < TOL  # ciega a ran(A^T)


def test_rejects_bad_arguments():
    m = random_mask(16, 16, 0.25)
    for modes in ((), ("h",), ("c", "c"), ("x",)):
        with pytest.raises(ValueError):
            SmoothNullModes(m, 0.5, modes)
    for p in (0, -0.1, 1.5):
        with pytest.raises(ValueError):
            SmoothNullModes(m, p)
    no_dc = m.clone()
    no_dc[0, 0] = 0.0
    with pytest.raises(ValueError):
        SmoothNullModes(no_dc, 0.5)
    with pytest.raises(ValueError):
        SmoothNullModes(torch.ones(16, 16), 0.5)


def test_float32_runs(gen):
    S = SmoothNullModes(random_mask(16, 16, 0.25), 0.5)
    x = rand_field(gen, 16, 16).float()
    c = S(x)
    assert c.dtype == torch.complex64 and S.project(x).dtype == torch.float32
    assert (S(S.adjoint(c)) - c).abs().max() < 1e-5

"""S de GSNR para un operador cualquiera: modos nulos más suaves del grafo de 4 vecinos."""
import numpy as np
import pytest
import torch

from conftest import TOL, dense_apply, dense_operator, rand_field
from oracle import gsnr_ops
from tsnr.hodge.projectors import TorusHodge
from tsnr.operators.blur import GaussianBlur
from tsnr.operators.hadamard import HadamardCS
from tsnr.operators.kspace import KSpaceMask, random_mask
from tsnr.operators.sampling import PointSampling, mosaic_mask
from tsnr.operators.superres import Downsampling
from tsnr.spectral.graphmodes import BOUNDARIES, GraphNullModes, grid_laplacian, null_spectrum
from tsnr.spectral.nullmodes import SmoothNullModes

N = 8
OPERATORS = {
    "sr": lambda: Downsampling(4),
    "mosaic": lambda: PointSampling(mosaic_mask(N, N)),
    "cs": lambda: HadamardCS((N, N), 0.25),
}


@pytest.mark.parametrize("boundary", BOUNDARIES)
def test_grid_laplacian_matches_dense(shape, gen, boundary):
    u = rand_field(gen, *shape)
    L = gsnr_ops.per_component(gsnr_ops.grid_laplacian(*shape, periodic=boundary == "periodic"))
    assert (grid_laplacian(u, boundary) - dense_apply(L, u)).abs().max() < TOL
    with pytest.raises(ValueError):
        grid_laplacian(u, "reflect")


def test_periodic_graph_laplacian_is_the_hodge_laplacian(shape, gen):
    u = rand_field(gen, *shape)
    assert (grid_laplacian(u, "periodic") - TorusHodge(*shape).laplacian(u)).abs().max() < TOL


@pytest.mark.parametrize("name", list(OPERATORS))
@pytest.mark.parametrize("boundary", BOUNDARIES)
def test_null_spectrum_matches_dense(name, boundary):
    """Autovectores de T = P_N L P_N dentro de ker A, ordenados por autovalor."""
    op = OPERATORS[name]()
    lam, V = null_spectrum(op, (N, N), boundary)
    A = dense_operator(op, N, N).numpy()
    PN = gsnr_ops.null_projector(A)
    L = gsnr_ops.per_component(gsnr_ops.grid_laplacian(N, N, periodic=boundary == "periodic"))
    q = int(round(np.trace(PN)))
    assert lam.shape == (q,) and V.shape == (q, 2 * N * N) and q == 2 * N * N - np.linalg.matrix_rank(A)
    assert (lam[1:] >= lam[:-1] - 1e-12).all() and lam.min() >= 0
    Vn = V.numpy()
    assert np.abs(Vn @ Vn.T - np.eye(q)).max() < TOL             # filas ortonormales
    assert np.abs(A @ Vn.T).max() < TOL                          # dentro de ker A
    T = PN @ L @ PN
    assert np.abs(T @ Vn.T - Vn.T * lam.numpy()).max() < 1e-8    # T v = lam v
    # y son todos los autovalores de T sobre ker A (los del rango de A^T no entran)
    ref = np.sort(np.linalg.eigvalsh(T + 100 * (np.eye(2 * N * N) - PN)))[:q]
    assert np.abs(ref - lam.numpy()).max() < 1e-8


@pytest.mark.parametrize("name", list(OPERATORS))
def test_modes_are_an_orthonormal_basis_inside_the_null_space(name, gen):
    op = OPERATORS[name]()
    S = GraphNullModes(op, (N, N), 0.4, dtype=torch.float64)
    x = rand_field(gen, N, N)
    c = S(x)
    assert c.shape == (3, S.rank) and S.adjoint(c).shape == x.shape
    assert (S(S.adjoint(c)) - c).abs().max() < TOL               # S S^T = I
    p = S.project(x)
    assert (S.project(p) - p).abs().max() < TOL and op(p).abs().max() < TOL
    assert (op.null_proj(p) - p).abs().max() < TOL               # S^T S x está en ker A
    assert (S.pinv(c) - S.adjoint(c)).abs().max() == 0
    assert S(op.pinv(op(x))).abs().max() < TOL                   # S es ciega a ran(A^T)
    assert (S.energy(c) - c.pow(2).sum(1)).abs().max() < TOL
    assert abs(S.mse(x, torch.zeros_like(x)) - S.energy(c).mean() / S.rank) < TOL


@pytest.mark.parametrize("name", list(OPERATORS))
def test_rank_follows_p_and_all_modes_give_the_null_projector(name, gen):
    op, x = OPERATORS[name](), rand_field(gen, N, N)
    spectrum = null_spectrum(op, (N, N))
    q = len(spectrum[0])
    ranks = []
    for p in (0.1, 0.4, 0.8):
        S = GraphNullModes(op, (N, N), p, dtype=torch.float64, spectrum=spectrum)
        assert S.n_null == q and S.rank >= round(p * q) and S.p_eff == S.rank / q
        assert S.rank == int((spectrum[0] <= S.tau * (1 + 1e-9) + 1e-12).sum())   # los empates entran juntos
        ranks.append(S.rank)
    assert ranks == sorted(ranks)
    full = GraphNullModes(op, (N, N), 1.0, dtype=torch.float64, spectrum=spectrum)
    assert full.rank == q and (full.project(x) - op.null_proj(x)).abs().max() < TOL


def test_smoother_modes_have_less_graph_energy(gen):
    """Los primeros modos son los de menor energía de Dirichlet x^T L x."""
    op = Downsampling(4)
    low = GraphNullModes(op, (N, N), 0.2, dtype=torch.float64)
    full = GraphNullModes(op, (N, N), 1.0, dtype=torch.float64)
    dirichlet = lambda V: (V.reshape(-1, 2, N, N) * grid_laplacian(V.reshape(-1, 2, N, N))).sum(dim=(1, 2, 3))
    assert dirichlet(low.V).max() <= dirichlet(full.V[low.rank:]).min() + 1e-9
    assert abs(float(dirichlet(low.V).max()) - low.tau) < 1e-8


def test_agrees_with_the_fourier_modes_when_the_operator_is_compatible(gen):
    """En espacio k y en el desenfoque, la S del grafo periódico es la de `SmoothNullModes` con g y c."""
    x = rand_field(gen, N, N)
    mask = random_mask(N, N, 0.25, seed=2)
    blur = GaussianBlur((N, N), 1.0, 0.05)
    for op, m in ((KSpaceMask(mask), mask), (blur, blur.measured)):
        graph = GraphNullModes(op.double(), (N, N), 0.5, dtype=torch.float64)
        fourier = SmoothNullModes(m, 0.5, ("g", "c")).double()
        assert graph.rank == fourier.rank and abs(graph.tau - fourier.tau) < 1e-9
        assert (graph.project(x) - fourier.project(x)).abs().max() < 1e-8


def test_rejects_bad_arguments():
    op = Downsampling(4)
    for p in (0.0, 1.5, -0.1):
        with pytest.raises(ValueError):
            GraphNullModes(op, (N, N), p)
    with pytest.raises(ValueError):
        GraphNullModes(op, (N, N), 0.5, boundary="reflect")
    with pytest.raises(ValueError):
        GraphNullModes(GaussianBlur((N, N), 1.0, rcond=0.0), (N, N), 0.5)    # sin espacio nulo

"""k = 0: Hodge de una imagen, grafos de 4 y 8 vecinos y los operadores de medida con 3 canales."""
import pytest
import torch

from conftest import TOL
from tsnr.complex.graph import BOUNDARIES, NEIGHBORS, graph_laplacian, spectral_bound
from tsnr.complex.grid import d0, d0T
from tsnr.hodge.projectors import TorusHodge
from tsnr.hodge.scalar import ScalarHodge
from tsnr.layer import TSNRLayer
from tsnr.metrics import IMAGE_NAMES, NAMES, image_metrics, metric_names, signal_metrics
from tsnr.operators.blur import GaussianBlur
from tsnr.operators.hadamard import HadamardCS
from tsnr.operators.sampling import PointSampling, bayer_mask
from tsnr.operators.superres import Downsampling

N, C = 16, 3
OPERATORS = {
    "sr": lambda: Downsampling(4),
    "blur": lambda: GaussianBlur((N, N), 1.0, 0.05),
    "mosaic": lambda: PointSampling(bayer_mask(N, N)),
    "cs": lambda: HadamardCS((N, N), 0.1),
}
EXACT = ("sr", "mosaic", "cs")           # espacio nulo exacto; el del desenfoque sale de la SVD truncada


def image(gen, B=4, n=N):
    return torch.randn(B, C, n, n, generator=gen, dtype=torch.float64)


def dense(fn, n=N, channels=C):
    """Matriz densa de un operador lineal sobre imágenes (channels, n, n): columna i = fn(e_i)."""
    size = channels * n * n
    basis = torch.eye(size, dtype=torch.float64).reshape(size, channels, n, n)
    return fn(basis).reshape(size, -1).T.contiguous()


def graph_matrix(H, W, neighbors, boundary):
    """Laplaciano de grafo denso (HW x HW) escrito arista a arista, desde la definición."""
    L = torch.zeros(H * W, H * W, dtype=torch.float64)
    steps = [(0, 1), (1, 0)] + ([(1, 1), (1, -1)] if neighbors == 8 else [])
    for i in range(H):
        for j in range(W):
            for di, dj in steps:
                a, b = i + di, j + dj
                if boundary == "periodic":
                    a, b = a % H, b % W
                elif not (0 <= a < H and 0 <= b < W):
                    continue
                p, q = i * W + j, a * W + b
                L[p, p] += 1
                L[q, q] += 1
                L[p, q] -= 1
                L[q, p] -= 1
    return L


# --------------------------------------------------------------------------
# Grafo
# --------------------------------------------------------------------------

@pytest.mark.parametrize("neighbors", NEIGHBORS)
@pytest.mark.parametrize("boundary", BOUNDARIES)
def test_graph_laplacian_matches_the_definition(shape, gen, neighbors, boundary):
    H, W = shape
    u = torch.randn(3, 2, H, W, generator=gen, dtype=torch.float64)
    L = graph_matrix(H, W, neighbors, boundary)
    ref = (u.reshape(3, 2, -1) @ L.T).reshape(u.shape)
    assert (graph_laplacian(u, neighbors, boundary) - ref).abs().max() < TOL
    lam = torch.linalg.eigvalsh(L)
    assert lam.min() > -1e-10 and lam.max() <= spectral_bound(neighbors) + 1e-10      # espectro en [0, cota]
    assert graph_laplacian(torch.ones_like(u), neighbors, boundary).abs().max() < TOL  # las constantes son armónicas
    assert int((lam < 1e-9).sum()) == 1                                                # beta_0 = 1: grafo conexo


def test_four_neighbour_periodic_laplacian_is_d0T_d0(shape, gen):
    """L_0 = delta_0^T delta_0 con los operadores de cofrontera del complejo."""
    phi = torch.randn(3, *shape, generator=gen, dtype=torch.float64)
    assert (graph_laplacian(phi, 4, "periodic") - d0T(d0(phi))).abs().max() < TOL


def test_graph_rejects_bad_arguments():
    u = torch.zeros(1, 4, 4)
    for neighbors, boundary in ((6, "open"), (4, "reflect")):
        with pytest.raises(ValueError):
            graph_laplacian(u, neighbors, boundary)
        with pytest.raises(ValueError):
            ScalarHodge(4, 4, neighbors, boundary)


# --------------------------------------------------------------------------
# Hodge con k = 0
# --------------------------------------------------------------------------

def test_scalar_projectors_are_a_resolution_of_the_identity(shape, gen):
    """sum_j Pi_j = I, idempotentes, simétricos y ortogonales entre sí."""
    H, W = shape
    hodge = ScalarHodge(H, W)
    assert hodge.modes == ("c", "h") and hodge.degree == 0
    size = C * H * W
    basis = torch.eye(size, dtype=torch.float64).reshape(size, C, H, W)
    P = {j: hodge.project(j, basis).reshape(size, size).T for j in hodge.modes}
    assert (P["c"] + P["h"] - torch.eye(size, dtype=torch.float64)).abs().max() < TOL
    for j in hodge.modes:
        assert (P[j] @ P[j] - P[j]).abs().max() < TOL and (P[j] - P[j].T).abs().max() < TOL
    assert (P["c"] @ P["h"]).abs().max() < TOL and (P["h"] @ P["c"]).abs().max() < TOL
    assert round(float(torch.trace(P["h"]))) == C                    # beta_0 = 1 por canal
    u = torch.randn(2, C, H, W, generator=gen, dtype=torch.float64)
    parts = hodge.split(u)
    assert all((parts[j] - hodge.project(j, u)).abs().max() < TOL for j in hodge.modes)
    with pytest.raises(ValueError):
        hodge.project("g", u)                                        # no hay parte gradiente


@pytest.mark.parametrize("neighbors", NEIGHBORS)
@pytest.mark.parametrize("boundary", BOUNDARIES)
def test_harmonic_part_is_the_kernel_of_the_laplacian(shape, gen, neighbors, boundary):
    """H^0 = ker L_0 y im(delta_0^T) = im L_0, sea cual sea el grafo."""
    hodge = ScalarHodge(*shape, neighbors, boundary)
    u = torch.randn(3, C, *shape, generator=gen, dtype=torch.float64)
    assert hodge.laplacian(hodge.project("h", u)).abs().max() < TOL
    assert hodge.project("h", hodge.laplacian(u)).abs().max() < TOL
    assert (hodge.project("c", hodge.laplacian(u)) - hodge.laplacian(u)).abs().max() < TOL
    assert hodge.lmax == spectral_bound(neighbors)


def test_torus_hodge_describes_itself():
    hodge = TorusHodge(8, 8)
    assert hodge.modes == ("g", "c", "h") and hodge.degree == 1 and hodge.lmax == 8.0
    assert metric_names(hodge) == NAMES and metric_names(ScalarHodge(8, 8)) == IMAGE_NAMES


# --------------------------------------------------------------------------
# Operadores de medida sobre imágenes de 3 canales
# --------------------------------------------------------------------------

def test_bayer_mask_observes_one_channel_per_pixel():
    m = bayer_mask(N, N)
    assert m.shape == (3, N, N) and (m.sum(0) == 1).all()
    assert [float(m[c].mean()) for c in range(3)] == [0.25, 0.5, 0.25]
    assert m[0, 0, 0] == 1 and m[1, 0, 1] == 1 and m[1, 1, 0] == 1 and m[2, 1, 1] == 1    # RGGB
    assert bayer_mask(N, N, "bggr")[2, 0, 0] == 1
    for bad in ((15, 16, "RGGB"), (16, 16, "RGB"), (16, 16, "RGGX")):
        with pytest.raises(ValueError):
            bayer_mask(*bad)


@pytest.mark.parametrize("name", list(OPERATORS))
def test_null_projector_is_an_orthogonal_projector_onto_ker_A(name, gen):
    """P_N idempotente y simétrico, A P_N ~ 0, y coincide con I - A^+ A de la matriz densa."""
    op = OPERATORS[name]()
    x = image(gen)
    PN = dense(op.null_proj)
    size = C * N * N
    assert (PN @ PN - PN).abs().max() < TOL and (PN - PN.T).abs().max() < TOL
    assert (op.null_proj(op.null_proj(x)) - op.null_proj(x)).abs().max() < TOL
    A = dense(op)
    assert (A @ PN).abs().max() < (0.05 + 1e-9 if name == "blur" else TOL)          # A P_N = 0 (o bajo el corte)
    assert (op.pinv(op(x)) + op.null_proj(x) - x).abs().max() < TOL                 # x = A^+ A x + P_N x
    if name in EXACT:
        ref = torch.eye(size, dtype=torch.float64) - torch.linalg.pinv(A, rcond=1e-10) @ A
        assert (PN - ref).abs().max() < 1e-8
        assert 0 < round(float(torch.trace(PN))) == size - int(torch.linalg.matrix_rank(A))
    # adjunto: <A x, y> = <x, A^T y>
    y = torch.randn(op(x).shape, generator=gen, dtype=torch.float64)
    if name == "mosaic":
        y = op(y)
    assert abs(float((op(x) * y).sum() - (x * op.adjoint(y)).sum())) < 1e-8


@pytest.mark.parametrize("name", list(OPERATORS))
def test_harmonic_head_only_matters_when_the_mean_is_not_measured(name, gen):
    """P_N Pi_h = 0 si las constantes se miden enteras (SR, desenfoque, Hadamard); con Bayer no."""
    op, hodge = OPERATORS[name](), ScalarHodge(N, N)
    x = image(gen)
    leak = op.null_proj(hodge.project("h", x)).abs().max()
    assert leak > 0.1 if name == "mosaic" else leak < TOL


@pytest.mark.parametrize("name", EXACT)
def test_layer_keeps_the_measurements_with_two_modes(name, gen):
    """x_hat = A^+ y + sum_{j in (c, h)} P_N Pi_j G_j cumple A x_hat = y sea cual sea G_j."""
    op, hodge = OPERATORS[name](), ScalarHodge(N, N)
    x = image(gen)
    y = op(x)
    heads = {j: image(gen) for j in hodge.modes}
    layer = TSNRLayer(op, hodge)
    assert layer.modes == ("c", "h")
    x_hat = layer(y, heads)
    assert (op(x_hat) - y).abs().max() < 1e-8
    # con las dos cabezas iguales, sum_j Pi_j = I: es la red de espacio nulo sin estructura
    same = layer(y, {j: heads["c"] for j in hodge.modes})
    assert (same - op.pinv(y) - op.null_proj(heads["c"])).abs().max() < 1e-8
    with pytest.raises(ValueError):
        TSNRLayer(op, hodge, modes=("g", "c"))


@pytest.mark.parametrize("name", list(OPERATORS))
def test_image_metrics(name, gen):
    op, hodge = OPERATORS[name](), ScalarHodge(N, N)
    x = torch.rand(5, C, N, N, generator=gen, dtype=torch.float64)
    y = op(x)
    x_hat = op.pinv(y) + 0.1 * op.null_proj(image(gen, 5))
    m = signal_metrics(op, hodge, x_hat, x, y)
    assert set(m) == set(IMAGE_NAMES) and all(v.shape == (5,) for v in m.values())
    assert (m["rmse"] ** 2 - m["rmse_null"] ** 2 - m["rmse_range"] ** 2).abs().max() < 1e-12
    assert (m["nrmse"] ** 2 - m["err_c"] ** 2 - m["err_h"] ** 2).abs().max() < 1e-12
    assert (m["null_c"] <= m["err_c"] + 1e-12).all() and (m["null_h"] <= m["err_h"] + 1e-12).all()
    mse = (x_hat - x).reshape(5, -1).pow(2).mean(1)
    assert (m["psnr"] - 10 * torch.log10(1 / mse)).abs().max() < 1e-9             # rango fijo de 1
    assert m["nrmse_range"].max() < 1e-9 and m["rmse_range"].max() < 1e-9          # sin ruido, el rango es exacto
    perfect = image_metrics(op, hodge, x, x, y)
    assert perfect["nrmse"].max() < 1e-12 and (perfect["ssim"] - 1).abs().max() < 1e-9

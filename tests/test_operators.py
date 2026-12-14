"""Super-resolución y muestreo de aristas (GSNR), y el modelo y = A x + w de todos los operadores."""
import numpy as np
import pytest
import torch

from conftest import TOL, dense_apply, dense_operator, rand_field
from oracle import gsnr_ops
from tsnr.hodge.projectors import TorusHodge
from tsnr.metrics import norm
from tsnr.operators.base import LinearOperator
from tsnr.operators.blur import GaussianBlur
from tsnr.operators.hadamard import HadamardCS
from tsnr.operators.kspace import KSpaceMask, random_mask
from tsnr.operators.sampling import PointSampling, mosaic_mask, random_edge_mask
from tsnr.operators.superres import Downsampling

N = 16
OPERATORS = {
    "blur": lambda: GaussianBlur((N, N), 1.0, 0.05),
    "sr": lambda: Downsampling(4, "average"),
    "sr_decimate": lambda: Downsampling(4, "decimate"),
    "mosaic": lambda: PointSampling(mosaic_mask(N, N)),
    "cs": lambda: HadamardCS((N, N), 0.1),
    "points": lambda: PointSampling(random_edge_mask(N, N, 0.25, seed=3)),
    "kspace": lambda: KSpaceMask(random_mask(N, N, 0.25, seed=3)),
}
REAL = [k for k in OPERATORS if k != "kspace"]


def as_real(y):
    return torch.view_as_real(y) if y.is_complex() else y


# --------------------------------------------------------------------------
# Super-resolución
# --------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["average", "decimate"])
def test_downsampling_matches_dense(shape, gen, mode):
    H, W = shape
    op, x = Downsampling(4, mode), rand_field(gen, H, W)
    dense = gsnr_ops.per_component(gsnr_ops.downsampling_matrix(H, W, 4, mode))
    assert np.abs(dense_operator(op, H, W).numpy() - dense).max() < TOL
    assert op(x).shape == (3, 2, H // 4, W // 4)
    y = torch.randn(3, 2, H // 4, W // 4, generator=gen, dtype=torch.float64)
    A = torch.from_numpy(dense)
    assert (op.adjoint(y).reshape(3, -1) - y.reshape(3, -1) @ A).abs().max() < TOL
    Ap = torch.from_numpy(np.linalg.pinv(dense, rcond=gsnr_ops.RCOND))
    assert (op.pinv(y).reshape(3, -1) - y.reshape(3, -1) @ Ap.T).abs().max() < TOL
    assert (op.null_proj(x) - dense_apply(gsnr_ops.null_projector(dense), x)).abs().max() < TOL


def test_downsampling_average_is_the_block_mean(gen):
    op, x = Downsampling(4), rand_field(gen, N, N)
    y = op(x)
    assert abs(float(y[0, 1, 2, 3]) - float(x[0, 1, 8:12, 12:16].mean())) < TOL
    assert (op(op.adjoint(y)) - y / 16).abs().max() < TOL        # A A^T = I / s^2
    assert (op.pinv(y) - 16 * op.adjoint(y)).abs().max() < TOL   # A^+ = s^2 A^T: replicar en el bloque
    assert (op.pinv(y)[0, 1, 8:12, 12:16] - y[0, 1, 2, 3]).abs().max() < TOL
    p = op.null_proj(x)
    assert op(p).abs().max() < TOL                               # P_N quita la media de cada bloque
    c = torch.ones(1, 2, N, N, dtype=torch.float64)
    assert op.null_proj(c).abs().max() < TOL                     # los constantes se miden: P_N Pi_h = 0


def test_downsampling_rejects_bad_arguments(gen):
    for factor in (1, 2.5, 0):
        with pytest.raises(ValueError):
            Downsampling(factor)
    with pytest.raises(ValueError):
        Downsampling(4, "bicubic")
    with pytest.raises(ValueError):
        Downsampling(3)(rand_field(gen, N, N))


# --------------------------------------------------------------------------
# Muestreo de aristas
# --------------------------------------------------------------------------

def test_mosaic_observes_one_edge_per_site(shape):
    H, W = shape
    m = mosaic_mask(H, W)
    assert m.shape == (2, H, W) and (m.sum(0) == 1).all()        # una arista por sitio
    assert m[0, 0, 0] == 1 and m[1, 0, 1] == 1 and m[0].sum() == H * W / 2
    assert torch.equal(m[0], m[0].roll(1, 0).roll(1, 1))         # tablero periódico en el toro
    assert torch.equal(m[0], 1 - m[0].roll(1, 1))
    with pytest.raises(ValueError):
        mosaic_mask(7, 8)


def test_random_edge_mask():
    m = random_edge_mask(N, N, 0.25, seed=0)
    assert m.shape == (2, N, N) and m.sum() == round(0.25 * 2 * N * N) and set(m.unique().tolist()) == {0.0, 1.0}
    assert torch.equal(m, random_edge_mask(N, N, 0.25, seed=0))
    assert not torch.equal(m, random_edge_mask(N, N, 0.25, seed=1))
    for fraction in (0.0, 1.0):
        with pytest.raises(ValueError):
            random_edge_mask(N, N, fraction)


def test_point_sampling(shape, gen):
    H, W = shape
    mask = random_edge_mask(H, W, 0.3, seed=1)
    op, x, y = PointSampling(mask), rand_field(gen, H, W), rand_field(gen, H, W)
    m = mask.double()
    assert torch.equal(op(x), m * x) and torch.equal(op.pinv(y), m * y) and torch.equal(op.adjoint(y), m * y)
    assert torch.equal(op.null_proj(x), (1 - m) * x)
    assert (op.null_proj(x) - LinearOperator.null_proj(op, x)).abs().max() < TOL
    dense = dense_operator(op, H, W).numpy()
    assert np.abs(dense - np.diag(m.reshape(-1).numpy())).max() == 0
    for bad in (torch.zeros(2, H, W), torch.ones(2, H, W), torch.ones(H, W), torch.ones(3, H, W)):
        with pytest.raises(ValueError):
            PointSampling(bad)


def test_sampling_does_not_measure_the_harmonic_part(gen):
    """Un campo constante no queda determinado por sus muestras: P_N Pi_h != 0."""
    op, hodge = PointSampling(mosaic_mask(N, N)), TorusHodge(N, N)
    c = torch.ones(1, 2, N, N, dtype=torch.float64)
    assert (norm(op.null_proj(c)) / norm(c) - 0.5 ** 0.5).abs().max() < TOL
    u = rand_field(gen, N, N)
    assert (op.null_proj(hodge.project("c", u)) - hodge.project("c", op.null_proj(u))).abs().max() > 1e-3


# --------------------------------------------------------------------------
# Todos los operadores: A, A^T, A^+ y P_N
# --------------------------------------------------------------------------

@pytest.mark.parametrize("name", REAL)
def test_adjoint_pinv_and_null_projector(name, gen):
    op, x, z = OPERATORS[name]().double(), rand_field(gen, N, N), rand_field(gen, N, N)
    y = torch.randn(op(x).shape, generator=gen, dtype=torch.float64)
    assert abs((op(x) * y).sum() - (x * op.adjoint(y)).sum()) < TOL          # <A x, y> = <x, A^T y>
    p = op.null_proj(x)
    assert (op.null_proj(p) - p).abs().max() < TOL                           # P_N^2 = P_N
    assert abs((p * z).sum() - (x * op.null_proj(z)).sum()) < TOL            # P_N^T = P_N
    assert (op.pinv(op(x)) + p - x).abs().max() < TOL                        # A^+ A + P_N = I
    assert (op.pinv(op(op.pinv(y))) - op.pinv(y)).abs().max() < TOL          # A^+ A A^+ = A^+
    assert op.null_proj(op.pinv(y)).abs().max() < TOL                        # ran(A^+) es ortogonal a ker A
    bound = TOL if name != "blur" else 0.05 * float(norm(p).max())           # SVD truncada: A P_N < rcond
    assert op(p).abs().max() < bound


@pytest.mark.parametrize("name", REAL)
def test_pinv_matches_dense(name, gen):
    op = OPERATORS[name]().double()
    A = dense_operator(op, N, N).numpy()
    y = torch.randn(3, *op(rand_field(gen, N, N)).shape[1:], generator=gen, dtype=torch.float64)
    Ap = torch.from_numpy(np.linalg.pinv(A, rcond=0.05 if name == "blur" else gsnr_ops.RCOND))
    assert (op.pinv(y).reshape(3, -1) - y.reshape(3, -1) @ Ap.T).abs().max() < TOL


# --------------------------------------------------------------------------
# Modelo directo de GSNR: y = A x + w
# --------------------------------------------------------------------------

@pytest.mark.parametrize("name", list(OPERATORS))
def test_measure_without_noise_is_the_operator(name, gen):
    op, x = OPERATORS[name](), rand_field(gen, N, N).float()
    assert torch.equal(op.measure(x), op(x)) and torch.equal(op.measure(x, 0.0), op(x))


@pytest.mark.parametrize("name", list(OPERATORS))
def test_measure_adds_white_noise_to_the_measurements(name):
    op, sigma = OPERATORS[name](), 0.1
    x = torch.randn(256, 2, N, N, generator=torch.Generator().manual_seed(0))
    g = lambda: torch.Generator().manual_seed(5)
    y, noisy = op(x), op.measure(x, sigma, g())
    assert noisy.shape == y.shape and noisy.dtype == y.dtype
    assert torch.equal(noisy, op.measure(x, sigma, g()))                     # reproducible con el generador
    assert not torch.equal(noisy, op.measure(x, sigma, torch.Generator().manual_seed(6)))
    w = noisy - y
    if name in ("mosaic", "points"):                                         # solo en las aristas observadas
        assert w[:, op.mask == 0].abs().max() == 0
        w = w[:, op.mask == 1]
    elif name == "kspace":                                                   # solo en las frecuencias medidas
        assert w[:, :, op.mask == 0].abs().max() == 0
        assert op.adjoint(noisy).dtype == torch.float32                      # siguen siendo medidas de un campo real
        assert (torch.fft.ifft2(noisy, norm="ortho").imag.abs().max()) < 1e-5
        w = w[:, :, op.mask == 1]
    rms = float(as_real(w).pow(2).sum().div(w.numel()).sqrt())               # E|w|^2 = sigma^2 por medida
    assert abs(rms - sigma) < 0.04 * sigma                                   # ~5 desviaciones con >= 8192 muestras
    assert abs(float(as_real(w).mean())) < 0.05 * sigma


def test_noise_reaches_the_reconstruction_through_the_pseudoinverse():
    """A^+ amplifica el ruido de las medidas: nada en espacio k, hasta 1 / rcond en el desenfoque."""
    x = torch.zeros(64, 2, N, N, dtype=torch.float64)
    rms = lambda op: float(op.pinv(op.measure(x, 0.1, torch.Generator().manual_seed(1))).pow(2).mean().sqrt())
    assert abs(rms(OPERATORS["kspace"]().double()) - 0.1 * 0.25 ** 0.5) < 0.01   # sigma * sqrt(fracción medida)
    mild, hard = rms(GaussianBlur((N, N), 1.0, 0.2).double()), rms(GaussianBlur((N, N), 1.0, 0.02).double())
    assert 0.1 < mild < hard and hard > 1.0
    assert abs(rms(Downsampling(4).double()) - 0.1) < 0.01                   # replicar no amplifica

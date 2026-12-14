"""Filtro de Wiener del desenfoque: la línea base lineal de la tabla secundaria."""
import numpy as np
import pytest
import torch

from conftest import SHARP, blob_fields
from tsnr.metrics import norm
from tsnr.operators.blur import GaussianBlur
from tsnr.operators.superres import Downsampling
from tsnr.spectral.wiener import WienerFilter, cross_spectrum

N, NOISE = 16, 0.05


@pytest.fixture
def op():
    return GaussianBlur((N, N), 1.0, 0.05).double()


@pytest.fixture
def x():
    return blob_fields(256, 1, mixed=True, width=SHARP).double()


def nrmse(x_hat, x):
    return float((norm(x_hat - x) / norm(x)).mean())


def test_cross_spectrum(x):
    C = cross_spectrum(x)
    assert C.shape == (N, N, 2, 2) and C.dtype == torch.complex128
    assert (C - C.transpose(-1, -2).conj()).abs().max() < 1e-9               # hermítica en cada frecuencia
    assert torch.linalg.eigvalsh(C).min() > -1e-9 * C.abs().max()            # y semidefinida positiva
    flip = C.flip(0, 1).roll((1, 1), (0, 1))
    assert (flip - C.conj()).abs().max() < 1e-9                              # campo real: C(-k) = conj(C(k))
    power = torch.diagonal(C, dim1=-2, dim2=-1).real.sum()
    assert abs(float(power) - N * N * float(x.pow(2).sum()) / len(x)) < 1e-6 * float(power)   # Parseval
    assert (cross_spectrum(x, chunk=50) - C).abs().max() < 1e-9 * C.abs().max()
    assert (cross_spectrum(x.float()) - C).abs().max() < 1e-5 * C.abs().max()


def test_gain_is_the_wiener_formula(op, x):
    """En cada frecuencia, G = h C (h^2 C + sigma^2 n I)^-1, con numpy."""
    C = cross_spectrum(x)
    W = WienerFilter(op, C, NOISE)
    h, Cn = op.symbol.numpy(), C.numpy()
    for k in ((0, 0), (0, 1), (3, 5), (8, 8), (15, 2)):
        ref = h[k] * Cn[k] @ np.linalg.inv(h[k] ** 2 * Cn[k] + NOISE ** 2 * N * N * np.eye(2))
        assert np.abs(W.gain[k].numpy() - ref).max() < 1e-9
    y = op.measure(x[:4], NOISE, torch.Generator().manual_seed(0))
    Y = torch.fft.fft2(y)
    manual = torch.fft.ifft2(torch.einsum("klij,bjkl->bikl", W.gain, Y))
    assert manual.imag.abs().max() < 1e-12 and (W(y) - manual.real).abs().max() < 1e-12
    assert (W(2 * y + y.roll(1, 0)) - 2 * W(y) - W(y).roll(1, 0)).abs().max() < 1e-12     # lineal
    assert W(y.float()).dtype == torch.float32


def test_without_noise_it_inverts_the_blur(op, x):
    """El desenfoque no tiene espacio nulo: sin ruido se recupera también lo que A^+ descarta."""
    W = WienerFilter(op, cross_spectrum(x))
    y = op(x)
    assert nrmse(op.pinv(y), x) > 0.25                                       # A^+ y con el corte 0.05
    assert nrmse(W(y), x) < 0.01
    assert float((norm(op.null_proj(W(y) - x)) / norm(op.null_proj(x))).mean()) < 0.05


def test_expected_error_matches_and_is_minimal(op, x):
    """Con el espectro de los propios datos, ninguna otra ganancia de Fourier da menos error esperado."""
    C = cross_spectrum(x)
    W = WienerFilter(op, C, NOISE)
    errors = []
    for seed in range(8):
        y = op.measure(x, NOISE, torch.Generator().manual_seed(seed))
        errors.append(float((W(y) - x).pow(2).mean()))
    expected = W.expected_mse(op, C)
    assert abs(sum(errors) / len(errors) - expected) < 0.02 * expected
    gain = W.gain.clone()
    for scale in (0.8, 0.95, 1.05, 1.2):
        W.gain = gain * scale
        assert W.expected_mse(op, C) > expected
    W.gain = gain.transpose(-1, -2)
    assert W.expected_mse(op, C) > expected
    # y gana a A^+ y con cualquier corte
    y = op.measure(x, NOISE, torch.Generator().manual_seed(0))
    W.gain = gain
    for rcond in (0.02, 0.05, 0.1, 0.2):
        assert nrmse(W(y), x) < nrmse(GaussianBlur((N, N), 1.0, rcond).double().pinv(y), x)


def test_uses_the_coupling_between_components():
    """En campos solenoidales u_x y u_y están ligadas: el filtro 2 x 2 gana al de cada componente por separado."""
    op = GaussianBlur((N, N), 1.0, 0.05).double()
    x = blob_fields(256, 1, width=SHARP).double()
    C = cross_spectrum(x)
    full = WienerFilter(op, C, NOISE)
    separate = WienerFilter(op, C * torch.eye(2), NOISE)
    assert full.expected_mse(op, C) < 0.9 * separate.expected_mse(op, C)
    y = op.measure(x, NOISE, torch.Generator().manual_seed(0))
    assert nrmse(full(y), x) < nrmse(separate(y), x)


def test_more_noise_means_less_recovered(op, x):
    C = cross_spectrum(x)
    errors = [WienerFilter(op, C, s).expected_mse(op, C) for s in (0.0, 0.01, 0.05, 0.2)]
    assert errors == sorted(errors) and errors[0] < 1e-4 < errors[-1] < 1    # entre el filtro inverso y no hacer nada


def test_rejects_bad_arguments(op, x):
    C = cross_spectrum(x)
    with pytest.raises(ValueError):
        WienerFilter(Downsampling(4), C)                                     # no es una convolución
    with pytest.raises(ValueError):
        WienerFilter(op, C, noise_std=-0.1)
    with pytest.raises(ValueError):
        WienerFilter(op, C[..., 0])

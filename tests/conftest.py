import os
import sys
from pathlib import Path

import pytest
import torch

from tsnr.data import cifar

sys.path.insert(0, str(Path(__file__).parent))

TOL = 1e-9
GRIDS = [(16, 16), (8, 12)]  # 16x16 como el oráculo; 8x12 para cazar H/W cruzados


@pytest.fixture(params=GRIDS, ids=lambda s: f"{s[0]}x{s[1]}")
def shape(request):
    return request.param


@pytest.fixture
def gen():
    return torch.Generator().manual_seed(1234)


def rand_field(gen, H, W, B=3):
    return torch.randn(B, 2, H, W, generator=gen, dtype=torch.float64)


def rand_scalar(gen, H, W, B=3):
    return torch.randn(B, H, W, generator=gen, dtype=torch.float64)


def dense_apply(M, u):
    """Aplica una matriz densa numpy a un lote de campos (B, 2, H, W)."""
    Mt = torch.from_numpy(M).to(u.dtype)
    return (u.reshape(u.shape[0], -1) @ Mt.T).reshape(u.shape)


def dense_operator(op, H, W):
    """Matriz densa (m x 2HW) float64 de un operador de medida real: columna i = A e_i."""
    n = 2 * H * W
    basis = torch.eye(n, dtype=torch.float64).reshape(n, 2, H, W)
    return op(basis).reshape(n, -1).T.contiguous()


@pytest.fixture(scope="session")
def cifar_data():
    """CIFAR-10 en datasets/. Si falta, los tests que lo usan FALLAN (no se saltan
    en silencio); para saltarlos a propósito, TSNR_SKIP_CIFAR=1."""
    if cifar.has_cifar10():
        return cifar.ensure_cifar10(download=False)
    if os.environ.get("TSNR_SKIP_CIFAR") == "1":
        pytest.skip("CIFAR-10 no está en datasets/ y TSNR_SKIP_CIFAR=1")
    pytest.fail("falta CIFAR-10 en datasets/: descárgalo con `python -m tsnr.data.cifar` "
                "(o salta estos tests a propósito con TSNR_SKIP_CIFAR=1)", pytrace=False)


SHARP = (0.5, 1.2)


def blob_fields(count, seed, n=16, mixed=False, width=(1.5, 3.0)):
    """Campos de juguete (count, 2, n, n) float32 con RMS 1: un vórtice gaussiano
    por campo y, si `mixed`, también una fuente gaussiana (parte gradiente).

    Están localizados en el espacio, así que sus frecuencias no medidas se
    pueden predecir desde las medidas. (Un campo gaussiano estacionario no
    serviría: sus coeficientes de Fourier son independientes.)

    `width` es el rango del ancho de los vórtices, en celdas. Con el de por
    defecto los campos son tan suaves que el desenfoque de GSNR no les quita
    nada (energía nula ~ 2e-5); `width=SHARP` deja estructura fina que perder.
    """
    from tsnr.complex.grid import d0, d1T
    g = torch.Generator().manual_seed(seed)

    width_range = width

    def blobs():
        center = torch.rand(count, 2, generator=g) * n
        width = width_range[0] + (width_range[1] - width_range[0]) * torch.rand(count, generator=g)
        sign = torch.randn(count, generator=g)
        r = torch.arange(n, dtype=torch.float32)
        dy = (r[None, :, None] - center[:, 0, None, None] + n / 2) % n - n / 2
        dx = (r[None, None, :] - center[:, 1, None, None] + n / 2) % n - n / 2
        return sign[:, None, None] * torch.exp(-(dx ** 2 + dy ** 2) / (2 * width[:, None, None] ** 2))

    u = d1T(blobs())
    if mixed:
        u = u + d0(blobs())
    return u / u.pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt()

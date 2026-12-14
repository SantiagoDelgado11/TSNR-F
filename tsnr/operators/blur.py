"""Desenfoque gaussiano: el modelo directo de la tarea de deblurring de GSNR.

En GSNR la matriz de medida H de esta tarea (`Deblur_A_matrix_<n>_sigma_<s>.pt`,
la que usa `predict_sx.py`) se saca de `deepinv.physics.BlurFFT` con el filtro
`gaussian_blur(sigma)`: una convolución periódica con un núcleo gaussiano
truncado, aplicada por canal. Aquí es el mismo operador, sin la matriz, aplicado
por componente del campo:

    A x = ifft2(h * fft2(x)).real,     h = fft2(núcleo centrado)

Con el mismo núcleo, `dense(A)` coincide con las matrices de GSNR a precisión
de float32 (7.6e-8 en 32 x 32 y 64 x 64, sigma 1 y 2).

El núcleo es real y simétrico, así que h es real y par y A es simétrica
(A^T = A). A no tiene espacio nulo exacto: con sigma = 1 sus valores singulares
|h(k)| bajan de 1 a 2e-4. GSNR lo resuelve sin decirlo, con la tolerancia por
defecto de `torch.linalg.pinv`; aquí el corte es explícito (`rcond`), una SVD
truncada:

    medidas:  |h(k)| >  rcond * max|h|     A^+ divide por h(k)
    nulas:    |h(k)| <= rcond * max|h|     A^+ pone 0;  P_N las deja pasar

P_N = I - A^+ A es entonces una máscara de Fourier, la misma en las dos
componentes: conmuta con los proyectores de Hodge (caso compatible), y como el
DC siempre se mide, P_N Pi_h = 0.

Lo que cambia respecto de un operador con espacio nulo exacto:

  - A P_N no es 0 sino menor que `rcond` en norma. `A x_hat = y` solo se cumple
    en las frecuencias medidas: A x_hat - y = A P_N (corrección - x), acotado
    por rcond |P_N (corrección - x)| (no por rcond |y|).
  - Las frecuencias que P_N llama nulas siguen en las medidas, atenuadas. Sin
    ruido un filtro inverso las recupera todas (el NRMSE de A^+ y baja de 0.34
    a 0 al bajar el corte de 0.05 a 0) y una red que vea A^T y aprende sobre
    todo a deshacer el desenfoque, no a rellenar un espacio nulo. El
    experimento solo tiene sentido con ruido en las medidas, y comparado con
    el filtro de Wiener (`tsnr.spectral.wiener`).
  - Con ruido, A^+ lo amplifica hasta 1 / rcond en la parte medida, y la ec. 2
    no lo corrige: `rcond` reparte el error entre ese ruido y la parte
    descartada (ver `experiments.BLUR`).
"""
import torch

from tsnr.operators.base import LinearOperator
from tsnr.operators.kspace import hermitian_flip


def gaussian_kernel(sigma):
    """Núcleo gaussiano isótropo de GSNR (`gaussian_blur(sigma)` de deepinv).

    Lado 2c + 1 con c = int(sigma / 0.3 + 1) (9 x 9 para sigma = 1), suma 1.
    """
    if not sigma > 0:
        raise ValueError(f"sigma debe ser positivo: {sigma!r}")
    c = int(sigma / 0.3 + 1)
    r = torch.arange(-c, c + 1, dtype=torch.float64)
    g = torch.exp(-(r[:, None] ** 2 + r[None, :] ** 2) / (2 * sigma ** 2))
    return g / g.sum()


def kernel_symbol(kernel, H, W):
    """Símbolo de Fourier (H, W) de la convolución periódica con `kernel`.

    El centro del núcleo va al origen; si el núcleo no cabe en la malla, se
    envuelve (convolución periódica de verdad).
    """
    kh, kw = kernel.shape
    i = ((torch.arange(kh) - kh // 2) % H)[:, None].expand(kh, kw)
    j = ((torch.arange(kw) - kw // 2) % W)[None, :].expand(kh, kw)
    pad = torch.zeros(H, W, dtype=kernel.dtype)
    pad.index_put_((i, j), kernel, accumulate=True)
    return torch.fft.fft2(pad)


class GaussianBlur(LinearOperator):
    """A x = núcleo gaussiano * x (convolución periódica), por componente.

    shape : (H, W) de la malla.
    sigma : desviación del núcleo, en celdas (GSNR usa 1, 2 y 3).
    rcond : corte relativo de la SVD truncada que define A^+ y P_N.

    `symbol` es h, `measured` la máscara (H, W) de frecuencias que A^+ invierte
    y `measured_fraction` su fracción.
    """

    compatible = True

    def __init__(self, shape, sigma=1.0, rcond=0.05):
        super().__init__()
        H, W = shape
        if not 0 <= rcond < 1:
            raise ValueError(f"rcond debe estar en [0, 1): {rcond!r}")
        symbol = kernel_symbol(gaussian_kernel(sigma), H, W)
        if float(symbol.imag.abs().max()) > 1e-12:
            raise ValueError("el núcleo no es simétrico: su símbolo no es real")
        symbol = symbol.real
        symbol = 0.5 * (symbol + hermitian_flip(symbol))      # par exacto: P_N de un campo real es real
        measured = symbol.abs() > rcond * symbol.abs().max()
        inverse = torch.zeros_like(symbol)
        inverse[measured] = 1.0 / symbol[measured]
        self.shape, self.sigma, self.rcond = (H, W), float(sigma), float(rcond)
        self.measured_fraction = float(measured.double().mean())
        self.register_buffer("symbol", symbol, persistent=False)
        self.register_buffer("inverse", inverse, persistent=False)
        self.register_buffer("measured", measured.to(torch.float32), persistent=False)

    def _filter(self, x, multiplier):
        if tuple(x.shape[-2:]) != self.shape:
            raise ValueError(f"el campo es de {tuple(x.shape[-2:])} y el operador de {self.shape}")
        return torch.fft.ifft2(multiplier.to(x.dtype) * torch.fft.fft2(x)).real

    def forward(self, x):
        return self._filter(x, self.symbol)

    def adjoint(self, y):
        return self._filter(y, self.symbol)

    def pinv(self, y):
        return self._filter(y, self.inverse)

    def null_proj(self, x):
        return self._filter(x, 1 - self.measured)

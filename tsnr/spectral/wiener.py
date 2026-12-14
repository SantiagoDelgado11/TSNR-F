"""Filtro de Wiener para el desenfoque: la línea base lineal, sin red.

Con y = A x + w, A una convolución periódica de símbolo h(k) (la misma en las
dos componentes) y w blanco de desviación sigma, el estimador lineal que
minimiza el error cuadrático medio entre los que son diagonales en Fourier es,
en cada frecuencia k,

    X_hat(k) = h C (h^2 C + sigma^2 n I)^-1 Y(k),      n = H W

con C(k) = E[X(k) X(k)^H] la matriz espectral cruzada 2 x 2 de las dos
componentes del campo (transformadas sin normalizar). C se estima con el
conjunto de entrenamiento (`cross_spectrum`).

Es la referencia que le faltaba a la tabla del desenfoque: dice cuánto se
recupera solo con estadística de segundo orden, sin aprender nada más. Sin
ruido es el filtro inverso y reconstruye el campo entero, porque el desenfoque
no tiene espacio nulo; con ruido, lo que queda por debajo del ruido se pierde
y ahí empieza el trabajo de la red. Al usar la matriz cruzada y no solo la
potencia de cada componente, aprovecha también la relación lineal entre u_x y
u_y (por ejemplo, que el campo sea solenoidal).

No tiene la forma A^+ y + (algo en el espacio nulo): también filtra el ruido de
la parte medida, cosa que la ec. 2 de TSNR no hace.
"""
import torch
from torch import nn

FLOOR = 1e-10       # regularización relativa cuando no hay ruido (filtro inverso)


def cross_spectrum(x, chunk=5000):
    """C(k) = media sobre los campos de X(k) X(k)^H -> complex128 (H, W, 2, 2).

    `x` es (N, 2, H, W); la transformada va sin normalizar.
    """
    total = torch.zeros(*x.shape[-2:], 2, 2, dtype=torch.complex128, device=x.device)
    for s in range(0, len(x), chunk):
        X = torch.fft.fft2(x[s:s + chunk].double())                    # (B, 2, H, W)
        total += torch.einsum("bikl,bjkl->klij", X, X.conj())
    return total / len(x)


class WienerFilter(nn.Module):
    """x_hat = W y, con W el filtro de Wiener 2 x 2 por frecuencia.

    op        : operador con símbolo real `op.symbol` (H, W) (`GaussianBlur`).
    spectrum  : C(k) de `cross_spectrum`, (H, W, 2, 2).
    noise_std : desviación del ruido de las medidas (0 = filtro inverso regularizado).
    """

    def __init__(self, op, spectrum, noise_std=0.0):
        super().__init__()
        if not hasattr(op, "symbol"):
            raise ValueError("el filtro de Wiener necesita un operador de convolución (con `symbol`)")
        if noise_std < 0:
            raise ValueError(f"noise_std no puede ser negativo: {noise_std!r}")
        h = op.symbol.to(torch.complex128)[..., None, None]            # (H, W, 1, 1)
        C = spectrum.to(device=h.device, dtype=torch.complex128)
        if C.shape != (*op.symbol.shape, 2, 2):
            raise ValueError(f"el espectro debe tener forma {(*op.symbol.shape, 2, 2)}: {tuple(C.shape)}")
        n = op.symbol.numel()
        noise = float(noise_std) ** 2 * n
        if noise == 0:
            noise = FLOOR * float(torch.diagonal(C, dim1=-2, dim2=-1).real.mean())
        eye = torch.eye(2, dtype=torch.complex128, device=h.device)
        gain = h * C @ torch.linalg.inv(h * h * C + noise * eye)       # (H, W, 2, 2)
        self.noise_std = float(noise_std)
        self.register_buffer("gain", gain, persistent=False)

    def forward(self, y):
        Y = torch.fft.fft2(y)
        X = torch.einsum("klij,bjkl->bikl", self.gain.to(Y.dtype), Y)
        return torch.fft.ifft2(X).real

    def expected_mse(self, op, spectrum):
        """Error cuadrático medio esperado por entrada del campo, si el campo
        tiene espectro `spectrum` y el ruido es el del filtro."""
        h = op.symbol.to(torch.complex128)[..., None, None]
        C = spectrum.to(device=h.device, dtype=torch.complex128)
        n = op.symbol.numel()
        R = self.gain * h - torch.eye(2, dtype=torch.complex128, device=h.device)
        signal = torch.einsum("klij,kljm,klim->", R, C, R.conj()).real
        noise = self.noise_std ** 2 * n * self.gain.abs().pow(2).sum()
        return float(signal + noise) / (2 * n * n)

"""TSNR-F: representación fibrada del espacio nulo.

El operador de medida ya dice cómo está organizado su espacio nulo. Tras un
reordenamiento sin pérdida Pi (pixel-unshuffle o corte en bandas) la imagen son
B sitios con F incógnitas cada uno, la fibra, y el operador mide cada sitio por
separado con la misma matriz a (r x F):

    A = (I_B (x) a) Pi,      A^+ = Pi^T (I_B (x) a^+),      P_N = Pi^T (I_B (x) P_f) Pi,   P_f = I_F - a^+ a

La red predice g, F canales por sitio, a la resolución de la base, y la capa
la encaja con una matriz fija por sitio (ec. 1 del resumen del método):

    x_hat = A^+ y + P_N Pi^T g      <=>      X_b = a^+ y_b + P_f g_b

Es la reconstrucción de TSNR (`A^+ y + P_N (.)` sobre la salida de la red) con
la red a la resolución de las medidas: `A x_hat = y` sea cual sea g, en una
sola pasada y sin algoritmo iterativo. Cuando el operador no tiene fibra (el
desenfoque) vale la forma general, que solo pide aplicar A y A^+:

    x_hat = g + A^+ (y - A g)

Una capa por operador de `tsnr.operators`, todas sin parámetros entrenables:

    capa            operador       base (a 128 x 128)   entra a la red                    salen
    SuperResLayer   Downsampling   32 x 32              y                         (3)     48 = 3 x 16 píxeles del bloque
    MosaicLayer     PointSampling  64 x 64              el mosaico empaquetado    (4)     12 = 3 x 4 valores de la celda
    HadamardLayer   HadamardCS     16 x 128             caracteres de banda medidos (6)   24 = 3 x 8 bandas
    BlurLayer       GaussianBlur   128 x 128            A^T y                     (3)     3 (no hay fibra)

Los canales de la fibra van por color, como en `pixel_shuffle`: canal = color * F + posición.

Interfaz común (`FiberLayer`):

    A(x), A_pinv(y)   el operador del repositorio y su pseudoinversa, tal cual
    net_input(y)      lo que ve la red, a la resolución de la base
    full(g)           Pi^T g: la salida de la red llevada a la imagen
    range_part(y)     A^+ y en forma de fibra (a^+ y_b)
    null_part(g)      P_N Pi^T g en forma de fibra (P_f g_b)
    forward(y, g)     x_hat = range_part(y) + null_part(g)
    in_channels, out_channels   canales de entrada y de salida de la red

`forward(y, g)` coincide con `A_pinv(y) + full(g) - A_pinv(A(full(g)))`: lo
comprueba `tests/test_tsnr_f.py` con los operadores del repositorio.

`TSNRF(layer, net)` junta la capa con la red: `layer(y, net(layer.net_input(y)))`.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

from tsnr.models.unet import UNetLeon
from tsnr.operators.blur import GaussianBlur
from tsnr.operators.hadamard import HadamardCS, fwht
from tsnr.operators.sampling import PointSampling
from tsnr.operators.superres import Downsampling

METHOD = "tsnr_f"                 # nombre del método en la configuración (`method: tsnr_f`)
BANDS = 8                         # Hadamard: bandas horizontales de la fibra


class FiberLayer(nn.Module):
    """Capa de reconstrucción de TSNR-F sobre el operador `op`. Sin parámetros."""

    in_channels = None
    out_channels = None

    def __init__(self, op):
        super().__init__()
        self.op = op

    def A(self, x):
        """A x, con el operador del repositorio."""
        return self.op(x)

    def A_pinv(self, y):
        """A^+ y, con el operador del repositorio."""
        return self.op.pinv(y)

    def net_input(self, y):
        """u: las medidas a la resolución de la base, (B, in_channels, h, w)."""
        raise NotImplementedError

    def full(self, g):
        """Pi^T g: la salida de la red (B, out_channels, h, w) como imagen (B, C, H, W)."""
        raise NotImplementedError

    def range_part(self, y):
        """A^+ y: a^+ y_b en cada sitio."""
        return self.op.pinv(y)

    def null_part(self, g):
        """P_N Pi^T g: P_f g_b en cada sitio."""
        raise NotImplementedError

    def forward(self, y, g):
        return self.range_part(y) + self.null_part(g)


class SuperResLayer(FiberLayer):
    """Super-resolución por media de bloque s x s (`Downsampling`, modo "average").

    Fibra: los s^2 píxeles del bloque, por color. a = (1/s^2) 1^T, a^+ = 1:
    A^+ replica la medida en el bloque y P_f quita la media de los s^2 canales.
    La red ve y, que ya está a la resolución de la base.
    """

    def __init__(self, op, channels=3):
        super().__init__(op)
        if not isinstance(op, Downsampling) or op.mode != "average":
            raise ValueError("SuperResLayer es la fibra de Downsampling con mode='average' (la media del bloque)")
        self.factor, self.channels = op.factor, int(channels)
        self.in_channels, self.out_channels = self.channels, self.channels * self.factor ** 2

    def net_input(self, y):
        return y

    def full(self, g):
        return F.pixel_shuffle(g, self.factor)

    def null_part(self, g):
        fiber = g.reshape(g.shape[0], self.channels, self.factor ** 2, *g.shape[-2:])
        return F.pixel_shuffle((fiber - fiber.mean(dim=2, keepdim=True)).reshape(g.shape), self.factor)


class MosaicLayer(FiberLayer):
    """Demosaicing (`PointSampling` con una máscara periódica de celda 2 x 2, la de Bayer).

    Fibra: los 4 C valores de la celda (12 con RGB), de los que se miden 4. a
    elige esos 4 canales: A^+ los coloca y P_f los anula en la salida de la red,
    que rellena los otros 8. El operador del repositorio entrega las medidas
    como imagen enmascarada (B, C, H, W); `net_input` las empaqueta en los 4
    canales medidos de la celda (con "RGGB": R, G, G, B).
    """

    cell = 2

    def __init__(self, op):
        super().__init__(op)
        if not isinstance(op, PointSampling):
            raise ValueError("MosaicLayer es la fibra de PointSampling (la máscara de Bayer)")
        mask = op.mask
        if mask.shape[-2] % self.cell or mask.shape[-1] % self.cell:
            raise ValueError(f"la celda de {self.cell} x {self.cell} no divide a la máscara {tuple(mask.shape)}")
        packed = F.pixel_unshuffle(mask[None], self.cell)[0]
        pattern = packed[:, 0, 0]
        if not bool((packed == pattern[:, None, None]).all()):
            raise ValueError("la máscara no se repite con la celda 2 x 2: el mosaico no tiene esta fibra")
        self.channels = mask.shape[0]
        self.register_buffer("measured", pattern.nonzero().flatten(), persistent=False)
        self.in_channels, self.out_channels = len(self.measured), self.channels * self.cell ** 2

    def net_input(self, y):
        return F.pixel_unshuffle(y, self.cell)[:, self.measured]

    def full(self, g):
        return F.pixel_shuffle(g, self.cell)

    def null_part(self, g):
        return F.pixel_shuffle(g.index_fill(1, self.measured, 0.0), self.cell)


class HadamardLayer(FiberLayer):
    """Primeras m filas de Hadamard en orden natural (`HadamardCS`), por color.

    Con la imagen aplanada por filas, H_n = H_F (x) H_B: la fila k de H_n es
    k = c B + j, con c el carácter de las F bandas horizontales (de H / F filas
    cada una) y j la frecuencia de Walsh dentro de la banda, de B = n / F
    posiciones. Fibra: las F bandas en la misma posición.
    Medir las m primeras filas es medir, de los caracteres de banda

        C_c[p] = (1/F) sum_b H_F[c, b] X[b, p]        (C_0 = media de las bandas)

    los q = m // B primeros enteros y, del siguiente, sus r = m % B primeros
    coeficientes de Walsh. A 128 x 128 con el 20 % (m = 3277) y F = 8: la media
    de las 8 bandas entera y 1229 de los 2048 coeficientes del segundo carácter.

    La capa fija esos coeficientes con transformadas de tamaño B (2048) en vez
    de n (16384) y deja a la red todo lo demás. La red ve los caracteres
    medidos como imágenes de la base, (H / F) x W.
    """

    def __init__(self, op, channels=3, bands=BANDS):
        super().__init__(op)
        if not isinstance(op, HadamardCS):
            raise ValueError("HadamardLayer es la fibra de HadamardCS")
        H, W = op.shape
        if bands < 2 or bands & (bands - 1) or H % bands:
            raise ValueError(f"el número de bandas debe ser una potencia de 2 que divida a la altura {H}: {bands!r}")
        self.channels, self.bands, self.base = int(channels), int(bands), (H // bands, W)
        self.size = op.n // bands                              # B: posiciones de la base
        self.full_chars, self.rest = divmod(op.m, self.size)   # q caracteres enteros y r coeficientes del siguiente
        self.chars = self.full_chars + bool(self.rest)         # caracteres con alguna medida
        index = torch.arange(self.chars)[:, None] & torch.arange(bands)[None, :]
        parity = sum((index >> bit) & 1 for bit in range(bands.bit_length()))
        self.register_buffer("signs", 1.0 - 2.0 * (parity % 2), persistent=False)       # H_F[c, b], c < chars
        self.register_buffer("keep", (torch.arange(self.size) < self.rest).float(), persistent=False)
        self.in_channels, self.out_channels = self.channels * self.chars, self.channels * bands

    def _characters(self, y):
        """Caracteres de banda de A^+ y, (B, C, chars, posiciones): los medidos, con ceros en lo que falta."""
        coeffs = F.pad(y, (0, self.chars * self.size - y.shape[-1]))
        return fwht(coeffs.reshape(*y.shape[:-1], self.chars, self.size)) / math.sqrt(self.op.n)

    def _spread(self, chars):
        """sum_c H_F[b, c] chars[c]: de caracteres de banda a la imagen (B, C, H, W)."""
        image = torch.einsum("cb,nkcp->nkbp", self.signs.to(chars.dtype), chars)
        return image.reshape(*chars.shape[:2], *self.op.shape)

    def net_input(self, y):
        return self._characters(y).reshape(y.shape[0], self.in_channels, *self.base)

    def full(self, g):
        return g.reshape(g.shape[0], self.channels, *self.op.shape)

    def range_part(self, y):
        return self._spread(self._characters(y))

    def null_part(self, g):
        fiber = g.reshape(g.shape[0], self.channels, self.bands, self.size)
        chars = torch.einsum("cb,nkbp->nkcp", self.signs.to(g.dtype), fiber) / self.bands
        if self.rest:                                          # del último carácter solo se miden r coeficientes
            low = fwht(fwht(chars[:, :, -1]) * self.keep.to(g.dtype)) / self.size
            chars = torch.cat([chars[:, :, :-1], low[:, :, None]], dim=2)
        return self.full(g) - self._spread(chars)


class BlurLayer(FiberLayer):
    """Desenfoque gaussiano (`GaussianBlur`): no hay fibra y la red sigue a resolución completa.

    Es la forma general x_hat = g + A^+ (y - A g): A^+ y fija las frecuencias
    retenidas por la pseudoinversa truncada y P_N, un filtro de Fourier, deja
    pasar de g solo las demás. La red ve A^T y. `A x_hat = y` vale solo en las
    frecuencias retenidas.
    """

    def __init__(self, op, channels=3):
        super().__init__(op)
        if not isinstance(op, GaussianBlur):
            raise ValueError("BlurLayer es la capa de GaussianBlur")
        self.channels = int(channels)
        self.in_channels = self.out_channels = self.channels

    def net_input(self, y):
        return self.op.adjoint(y)

    def full(self, g):
        return g

    def null_part(self, g):
        return self.op.null_proj(g)


def build_layer(op, channels=3):
    """Capa de TSNR-F del operador `op` (uno de los cuatro modelos directos de imágenes)."""
    if isinstance(op, Downsampling):
        return SuperResLayer(op, channels)
    if isinstance(op, PointSampling):
        return MosaicLayer(op)
    if isinstance(op, HadamardCS):
        return HadamardLayer(op, channels)
    if isinstance(op, GaussianBlur):
        return BlurLayer(op, channels)
    raise ValueError(f"TSNR-F no tiene capa para el operador {type(op).__name__}")


class TSNRF(nn.Module):
    """x_hat = layer(y, net(layer.net_input(y))): la red a la resolución de la base y la capa fija.

    La red queda en `unet`, como en los demás modelos del repositorio (mismos
    nombres en los pesos guardados, y `tsnr.cost` la encuentra ahí).
    """

    def __init__(self, layer, net):
        super().__init__()
        self.layer, self.unet = layer, net

    def backproject(self, y):
        """Lo que ve la red (el `backproject` de los demás modelos): `layer.net_input(y)`."""
        return self.layer.net_input(y)

    def forward(self, y):
        return self.layer(y, self.unet(self.layer.net_input(y)))


def build_tsnrf(op, channels=3, base_channel=64, padding_mode="zeros"):
    """TSNR-F sobre `op`: su capa y la `UNetLeon` del repositorio, de la que solo
    cambian los canales de entrada y de salida (los de la capa)."""
    layer = build_layer(op, channels)
    return TSNRF(layer, UNetLeon(layer.in_channels, base_channel, padding_mode, out_channels=layer.out_channels))

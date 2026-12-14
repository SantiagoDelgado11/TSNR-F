"""Compressed sensing con Hadamard: el modelo directo de la tarea CS de GSNR.

En GSNR, H son las primeras filas (el 10 %) de la matriz de Hadamard de
Sylvester de orden n, `hadamard(n)[:m]` en `SPC_UTILS_PredCov.py`, aplicadas a
la imagen aplanada por filas, canal a canal. Aquí es lo mismo por componente
del campo, con la transformada rápida en vez de la matriz:

    A x = (H_n x)[:m] / sqrt(n),     m = round(fraction * n),  n = H W

La única diferencia es el factor 1 / sqrt(n): GSNR deja las entradas en ±1.
Con él las filas son ortonormales (A A^T = I), así que A^+ = A^T, P_N = I - A^T A
y el ruido de las medidas tiene la misma escala que el campo. El espacio nulo es
el mismo.

No conmuta con los proyectores de Hodge. La primera fila es constante: los
campos constantes se miden enteros y P_N Pi_h = 0.
"""
import math

import torch

from tsnr.operators.base import LinearOperator


def fwht(x):
    """H_n x sobre la última dimensión, con H_n la matriz de Hadamard de
    Sylvester (orden natural, sin normalizar): H_2n = [[H_n, H_n], [H_n, -H_n]]."""
    n = x.shape[-1]
    if n < 1 or n & (n - 1):
        raise ValueError(f"la longitud debe ser una potencia de 2: {n}")
    lead, h = x.shape[:-1], 1
    while h < n:
        x = x.reshape(*lead, n // (2 * h), 2, h)
        a, b = x[..., 0, :], x[..., 1, :]
        x = torch.stack([a + b, a - b], dim=-2)
        h *= 2
    return x.reshape(*lead, n)


class HadamardCS(LinearOperator):
    """A: (B, C, H, W) -> (B, C, m), las primeras m filas de Hadamard.

    shape    : (H, W) de la malla; H W debe ser una potencia de 2.
    fraction : m / n, la fracción de filas medidas (GSNR usa 0.1).
    """

    def __init__(self, shape, fraction=0.1):
        super().__init__()
        H, W = shape
        n = H * W
        if n & (n - 1):
            raise ValueError(f"Hadamard necesita una malla con H W potencia de 2: {(H, W)}")
        if not 0 < fraction < 1:
            raise ValueError(f"fraction debe estar en (0, 1): {fraction!r}")
        self.shape, self.n = (H, W), n
        self.m = max(1, min(n - 1, round(fraction * n)))
        self.fraction = self.m / n

    def _coeffs(self, x):
        if tuple(x.shape[-2:]) != self.shape:
            raise ValueError(f"el campo es de {tuple(x.shape[-2:])} y el operador de {self.shape}")
        return fwht(x.flatten(-2)) / math.sqrt(self.n)

    def _field(self, c):
        return (fwht(c) / math.sqrt(self.n)).reshape(*c.shape[:-1], *self.shape)

    def forward(self, x):
        return self._coeffs(x)[..., :self.m]

    def adjoint(self, y):
        c = y.new_zeros(*y.shape[:-1], self.n)
        c[..., :self.m] = y
        return self._field(c)

    def pinv(self, y):
        return self.adjoint(y)

    def null_proj(self, x):
        c = self._coeffs(x).clone()
        c[..., :self.m] = 0
        return self._field(c)

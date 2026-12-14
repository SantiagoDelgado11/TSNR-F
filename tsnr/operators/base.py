"""Interfaz de operador de medida lineal.

El modelo directo es el de GSNR (ec. 1 del artículo):

    y = A x + w,   w ~ N(0, sigma^2 I)

con el ruido en el dominio de las medidas (`measure`).
"""
import torch
from torch import nn


class LinearOperator(nn.Module):
    def forward(self, x):
        """A x"""
        raise NotImplementedError

    def adjoint(self, y):
        """A^T y"""
        raise NotImplementedError

    def pinv(self, y):
        """A^+ y"""
        raise NotImplementedError

    def null_proj(self, x):
        """P_N x = x - A^+ A x"""
        return x - self.pinv(self.forward(x))

    def noise(self, y, generator=None):
        """Ruido blanco de varianza 1 con la forma de las medidas `y`.

        Los operadores cuyas medidas no llenan su contenedor (frecuencias o
        aristas no observadas) lo redefinen para ponerlo solo donde se mide.
        """
        return torch.randn(y.shape, device=y.device, dtype=y.dtype, generator=generator)

    def measure(self, x, noise_std=0.0, generator=None):
        """y = A x + w, con w blanco de desviación `noise_std` en las medidas."""
        y = self.forward(x)
        if noise_std:
            y = y + noise_std * self.noise(y, generator)
        return y

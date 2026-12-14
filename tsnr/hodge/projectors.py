"""Descomposición de Hodge de 1-cocadenas en el toro, por FFT."""
import math

import torch
from torch import nn

from tsnr.complex.grid import d0, d0T, d1, d1T

MODES = ("g", "c", "h")


class TorusHodge(nn.Module):
    """Proyectores Pi_g (gradiente), Pi_c (rotacional), Pi_h (armónico).

    Sin parámetros. Los símbolos de Fourier se guardan en complex128 y se
    convierten al dtype de la entrada en cada llamada. `modes`, `degree` y
    `lmax` (cota del espectro de L_1) describen la descomposición a quien la
    usa sin saber si es esta o la de 0-cocadenas (`tsnr.hodge.scalar`).
    """

    modes = MODES
    degree = 1
    lmax = 8.0

    def __init__(self, H, W):
        super().__init__()
        self.H, self.W = H, W
        fx = torch.fft.fftfreq(W, dtype=torch.float64)
        fy = torch.fft.fftfreq(H, dtype=torch.float64)
        dx = torch.exp(2j * math.pi * fx)[None, :] - 1  # d0 a lo largo de dim -1
        dy = torch.exp(2j * math.pi * fy)[:, None] - 1  # d0 a lo largo de dim -2
        lam = dx.abs() ** 2 + dy.abs() ** 2             # símbolo de L_0 y de L_1
        inv_lam = torch.zeros_like(lam)
        nz = lam > 1e-14
        inv_lam[nz] = 1.0 / lam[nz]                     # modo (0,0) -> 0
        self.register_buffer("dx", dx, persistent=False)
        self.register_buffer("dy", dy, persistent=False)
        self.register_buffer("lam", lam, persistent=False)
        self.register_buffer("inv_lam", inv_lam, persistent=False)

    def _grad_part(self, u):
        U = torch.fft.fft2(u)
        dx, dy = self.dx.to(U.dtype), self.dy.to(U.dtype)
        phi = (dx.conj() * U[:, 0] + dy.conj() * U[:, 1]) * self.inv_lam.to(u.dtype)
        return torch.fft.ifft2(torch.stack([dx * phi, dy * phi], dim=1)).real

    @staticmethod
    def _harm_part(u):
        return u.mean(dim=(-2, -1), keepdim=True).expand_as(u)

    def project(self, j, u):
        if j == "g":
            return self._grad_part(u)
        if j == "h":
            return self._harm_part(u)
        if j == "c":
            return u - self._grad_part(u) - self._harm_part(u)
        raise ValueError(f"modo desconocido: {j!r}")

    def split(self, u):
        g, h = self._grad_part(u), self._harm_part(u)
        return {"g": g, "c": u - g - h, "h": h}

    def potentials(self, u):
        """-> (phi, psi) de media cero, con u = d0(phi) + d1T(psi) + Pi_h u.

        phi (en vértices) resuelve d0T d0 phi = d0T u y psi (en caras)
        d1 d1T psi = d1 u; en el toro los dos laplacianos tienen el símbolo `lam`.
        """
        inv = self.inv_lam.to(u.dtype)
        solve = lambda s: torch.fft.ifft2(torch.fft.fft2(s) * inv).real
        return solve(d0T(u)), solve(d1(u))

    def laplacian(self, u):
        """L_1 u = d0 d0^T u + d1^T d1 u."""
        return d0(d0T(u)) + d1T(d1(u))

    def component_laplacian(self, j, u):
        """L_j u = Pi_j L_1 Pi_j u, la parte del laplaciano que ve el tipo j:

            g  d0 d0^T   (laplaciano «hacia abajo»: mide lo rugosa que es la divergencia)
            c  d1^T d1   (laplaciano «hacia arriba»: lo rugoso que es el rotacional)
            h  0         (el espacio armónico es el núcleo de L_1)

        Los tres suman L_1 y cada uno se anula fuera de su tipo, así que no hace
        falta proyectar: sin FFT. Espectro en [0, `lmax`], como el de L_1.
        """
        if j == "g":
            return d0(d0T(u))
        if j == "c":
            return d1T(d1(u))
        if j == "h":
            return torch.zeros_like(u)
        raise ValueError(f"modo desconocido: {j!r}")

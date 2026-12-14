"""S: los modos más suaves del espacio nulo, por componente de Hodge.

Es el análogo topológico de la matriz `S` de GSNR. Allí `S` son los `p`
autovectores más suaves de `T = P_n L P_n` (L = laplaciano de grafo sobre
píxeles). Aquí la señal es una 1-cocadena en el toro y

    T_J = P_N Pi_J L_1 Pi_J P_N,    J subconjunto de {"g", "c"},

con `L_1` el laplaciano de Hodge y `Pi_J` los proyectores de Hodge elegidos.

Con una máscara en espacio k, `P_N`, `L_1` y `Pi_j` conmutan y son diagonales
en Fourier: los autovectores de `T_J` son modos de Fourier en las frecuencias
no medidas, con autovalor `lam(k)`, y en cada frecuencia hay una dirección
gradiente y una rotacional. Por eso `S` se aplica con FFT, sin matrices ni
autodescomposición:

    (S x)_j(k) = sel(k) * <e_j(k), fft2(x)(k)>,   sel = no medida y lam <= tau

con `e_g = (dx, dy) / sqrt(lam)` y `e_c = (-conj(dy), conj(dx)) / sqrt(lam)`,
es decir `S_g x ~ fft2(d0T x) / sqrt(lam)` y `S_c x ~ fft2(d1 x) / sqrt(lam)`.

La parte armónica (k = 0) no entra: el DC siempre se mide, así que no tiene
componente en el espacio nulo.
"""
import math

import torch

from tsnr.operators.base import LinearOperator

NULL_MODES = ("g", "c")


class SmoothNullModes(LinearOperator):
    """Coeficientes de un campo en los modos nulos más suaves.

    mask   : máscara (H, W) de 0/1 del operador de medida (hermítica).
    p      : fracción de los modos nulos de cada componente que se conserva.
    modes  : componentes de Hodge incluidas, subconjunto de ("g", "c").

    `forward` = S x   -> complejo (B, len(modes), H, W), cero fuera de `sel`.
    `adjoint` = S^T c -> campo real (B, 2, H, W).
    Las filas de S son ortonormales: S S^T = I, y S^T S (`project`) es el
    proyector ortogonal sobre el subespacio elegido, contenido en N(A).

    Los empates en `lam` (k y -k, reflexiones) entran juntos para que el
    proyector sea real, así que pueden sobrar unas pocas frecuencias: `p_eff`
    es la fracción realmente usada y `rank` la dimensión real del subespacio.
    """

    def __init__(self, mask, p, modes=("c",)):
        super().__init__()
        modes = tuple(modes)
        if not modes or len(set(modes)) != len(modes) or any(j not in NULL_MODES for j in modes):
            raise ValueError(f"modes debe ser un subconjunto no vacío de {NULL_MODES}: {modes!r}")
        if not 0 < p <= 1:
            raise ValueError(f"p debe estar en (0, 1]: {p!r}")
        mask = torch.as_tensor(mask)
        if mask.ndim != 2:
            raise ValueError("la máscara debe tener forma (H, W)")
        H, W = mask.shape
        fx = torch.fft.fftfreq(W, dtype=torch.float64)
        fy = torch.fft.fftfreq(H, dtype=torch.float64)
        dx = (torch.exp(2j * math.pi * fx)[None, :] - 1).expand(H, W)
        dy = (torch.exp(2j * math.pi * fy)[:, None] - 1).expand(H, W)
        lam = dx.abs() ** 2 + dy.abs() ** 2

        null = mask == 0
        if null[0, 0]:
            raise ValueError("la máscara debe incluir el DC")
        n_null = int(null.sum())
        if n_null == 0:
            raise ValueError("la máscara mide todas las frecuencias: no hay espacio nulo")
        target = max(1, min(n_null, round(p * n_null)))
        tau = lam[null].sort().values[target - 1]
        sel = null & (lam <= tau * (1 + 1e-9))

        inv_sqrt = torch.zeros_like(lam)
        inv_sqrt[lam > 1e-14] = lam[lam > 1e-14].rsqrt()
        self.modes = modes
        self.p = float(p)
        self.tau = float(tau)
        self.n_null = n_null
        self.n_sel = int(sel.sum())
        self.p_eff = self.n_sel / n_null
        self.rank = len(modes) * self.n_sel
        self.register_buffer("sel", sel.to(torch.float32), persistent=False)
        self.register_buffer("ex", dx * inv_sqrt, persistent=False)  # e_g = (ex, ey)
        self.register_buffer("ey", dy * inv_sqrt, persistent=False)

    def forward(self, x):
        X = torch.fft.fft2(x, norm="ortho")
        ex, ey = self.ex.to(X.dtype), self.ey.to(X.dtype)
        out = []
        for j in self.modes:
            if j == "g":
                c = ex.conj() * X[:, 0] + ey.conj() * X[:, 1]
            else:
                c = ex * X[:, 1] - ey * X[:, 0]
            out.append(self.sel * c)
        return torch.stack(out, dim=1)

    def adjoint(self, c):
        ex, ey = self.ex.to(c.dtype), self.ey.to(c.dtype)
        ux = torch.zeros_like(c[:, 0])
        uy = torch.zeros_like(c[:, 0])
        for m, j in enumerate(self.modes):
            cm = self.sel * c[:, m]
            if j == "g":
                ux, uy = ux + ex * cm, uy + ey * cm
            else:
                ux, uy = ux - ey.conj() * cm, uy + ex.conj() * cm
        return torch.fft.ifft2(torch.stack([ux, uy], dim=1), norm="ortho").real

    def pinv(self, c):
        return self.adjoint(c)

    def project(self, x):
        """S^T S x: la parte de x en los modos nulos suaves elegidos."""
        return self.adjoint(self.forward(x))

    def energy(self, c):
        """||c||^2 por muestra (B,), con c = S x."""
        return c.abs().pow(2).sum(dim=(1, 2, 3))

    def mse(self, x_hat, x):
        """mean((S x_hat - S x)^2) sobre lote y coeficientes: la pérdida de GSNR."""
        return self.energy(self.forward(x_hat) - self.forward(x)).mean() / self.rank

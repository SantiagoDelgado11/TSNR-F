"""S de GSNR para un operador cualquiera: los modos nulos más suaves de un grafo.

Como en GSNR (`comput_gnsr_matrix.py`), S son autovectores de

    T = P_N L P_N,

con P_N el proyector al espacio nulo del operador de medida y L el laplaciano
del grafo de vecinos (4 vecinos) sobre la malla, aplicado por componente del
campo igual que allí se aplica por canal (L = I_2 ⊗ L_malla). Se conservan los
`p` más suaves *del espacio nulo*.

Diferencias con el código de GSNR, a propósito:

  - Allí se piden a ARPACK los autovectores de T de menor autovalor, y entre
    ellos entran los del rango de A^T (autovalor 0), que no son espacio nulo.
    Aquí se separan: solo cuentan los autovectores que están en ker A.
  - El grafo es periódico por defecto ("periodic"), porque el dominio es un
    toro; con él L coincide con el laplaciano de Hodge L_1. "open" es la malla
    con bordes de GSNR (`grid_laplacian`).

Esta S es una matriz densa (rango x 2HW), como en GSNR: se obtiene por
autodescomposición de una matriz 2HW x 2HW. Vale para mallas pequeñas (a
32 x 32 son 2048 x 2048). Con máscara en espacio k no hace falta: ver
`nullmodes.SmoothNullModes`, que hace lo mismo con FFT.
"""
import torch

from tsnr.complex.graph import graph_laplacian
from tsnr.operators.base import LinearOperator

BOUNDARIES = ("periodic", "open")
LMAX = 8.0          # cota del espectro del laplaciano de 4 vecinos


def grid_laplacian(u, boundary="periodic"):
    """Laplaciano de 4 vecinos (grado menos vecinos) sobre las dos últimas dimensiones."""
    if boundary not in BOUNDARIES:
        raise ValueError(f"borde desconocido: {boundary!r} (opciones: {BOUNDARIES})")
    return graph_laplacian(u, 4, boundary)


@torch.no_grad()
def null_spectrum(op, shape, boundary="periodic"):
    """Autodescomposición de T = P_N L P_N restringida a ker A.

    -> (lam, V): autovalores crecientes (q,) y autovectores en filas (q, 2HW),
    ortonormales y contenidos en ker A; q = dim ker A. En float64 y en CPU.
    """
    H, W = shape
    n = 2 * H * W
    basis = torch.eye(n, dtype=torch.float64).reshape(n, 2, H, W)
    PN = op.null_proj(basis.to(next(op.buffers(), basis).device)).reshape(n, n).cpu().double()
    PN = 0.5 * (PN + PN.T)
    L = grid_laplacian(basis, boundary).reshape(n, n)
    # Fuera de ker A se suma una constante mayor que todo el espectro de L:
    # así los autovectores del rango quedan al final y no se confunden con
    # modos nulos de autovalor pequeño.
    M = PN @ L @ PN + 2 * LMAX * (torch.eye(n, dtype=torch.float64) - PN)
    lam, V = torch.linalg.eigh(0.5 * (M + M.T))
    q = int(round(float(torch.trace(PN))))
    return lam[:q].clamp_min(0.0), V[:, :q].T.contiguous()


class GraphNullModes(LinearOperator):
    """Coeficientes de un campo en los modos nulos más suaves del grafo.

    op       : operador de medida (se usa su `null_proj`).
    shape    : (H, W) de la malla.
    p        : fracción de los modos nulos que se conserva.
    boundary : "periodic" (toro) u "open" (malla con bordes, como GSNR).
    dtype    : tipo de la matriz guardada (float64 para tests).
    spectrum : resultado de `null_spectrum`, para no repetir la autodescomposición.

    `forward` = S x -> (B, rank);  `adjoint` = S^T c -> campo (B, 2, H, W).
    S S^T = I y S^T S (`project`) es el proyector ortogonal sobre el subespacio
    elegido, contenido en ker A. Los autovalores empatados en el corte entran
    todos, para que el subespacio no dependa de cómo se ordenen: `p_eff` es la
    fracción realmente usada y `rank` su dimensión.
    """

    def __init__(self, op, shape, p, boundary="periodic", dtype=torch.float32, spectrum=None):
        super().__init__()
        if not 0 < p <= 1:
            raise ValueError(f"p debe estar en (0, 1]: {p!r}")
        if boundary not in BOUNDARIES:
            raise ValueError(f"borde desconocido: {boundary!r} (opciones: {BOUNDARIES})")
        lam, V = null_spectrum(op, shape, boundary) if spectrum is None else spectrum
        n_null = len(lam)
        if n_null == 0:
            raise ValueError("el operador no tiene espacio nulo")
        target = max(1, min(n_null, round(p * n_null)))
        tau = float(lam[target - 1])
        rank = int((lam <= tau * (1 + 1e-9) + 1e-12).sum())
        self.shape, self.boundary = tuple(shape), boundary
        self.p, self.tau = float(p), tau
        self.n_null, self.rank, self.p_eff = n_null, rank, rank / n_null
        self.register_buffer("V", V[:rank].to(dtype), persistent=False)

    def forward(self, x):
        return x.reshape(x.shape[0], -1) @ self.V.T

    def adjoint(self, c):
        return (c @ self.V).reshape(c.shape[0], 2, *self.shape)

    def pinv(self, c):
        return self.adjoint(c)

    def project(self, x):
        """S^T S x: la parte de x en los modos nulos suaves elegidos."""
        return self.adjoint(self.forward(x))

    def energy(self, c):
        """||c||^2 por muestra (B,), con c = S x."""
        return c.pow(2).sum(dim=1)

    def mse(self, x_hat, x):
        """mean((S x_hat - S x)^2) sobre lote y coeficientes: la pérdida de GSNR."""
        return self.energy(self.forward(x_hat) - self.forward(x)).mean() / self.rank

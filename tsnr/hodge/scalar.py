"""Descomposición de Hodge de 0-cocadenas: una imagen, canal a canal.

Con k = 0 no hay cocadenas de grado -1, así que im(delta_{-1}) = 0 y

    C^0 = im(delta_0^T) (+) H^0,      H^0 = ker L_0 = constantes,   beta_0 = 1

No hay componente gradiente. La parte armónica de cada canal es un solo
número, su media, y lo demás es la parte coexacta:

    Pi_h u = media espacial de cada canal
    Pi_c u = u - Pi_h u

Esto vale para cualquier grafo conexo sobre la malla (4 u 8 vecinos, con borde
o periódico): el grafo solo cambia el laplaciano L_0, no la descomposición. Por
eso en imágenes TSNR no tiene nada más que separar y se reduce a GSNR
(`docs/TSNR_como_subir_rendimiento.md`, §0.1): sirve de control, no de mejora.

Misma interfaz que `TorusHodge` (`project`, `split`, `laplacian`), con los modos
("c", "h") y `degree = 0`.
"""
from torch import nn

from tsnr.complex.graph import check_graph, graph_laplacian, spectral_bound

MODES = ("c", "h")


class ScalarHodge(nn.Module):
    """Proyectores Pi_c (coexacto) y Pi_h (armónico) de una imagen (B, C, H, W).

    neighbors, boundary : el grafo de L_0 (ver `tsnr.complex.graph`).
    `lmax` es la cota del espectro de L_0, para los filtros de Chebyshev.
    """

    modes = MODES
    degree = 0

    def __init__(self, H, W, neighbors=4, boundary="open"):
        super().__init__()
        self.H, self.W = H, W
        self.neighbors, self.boundary = neighbors, boundary
        check_graph(neighbors, boundary)
        self.lmax = spectral_bound(neighbors)

    @staticmethod
    def _harm_part(u):
        return u.mean(dim=(-2, -1), keepdim=True).expand_as(u)

    def project(self, j, u):
        if j == "h":
            return self._harm_part(u)
        if j == "c":
            return u - self._harm_part(u)
        raise ValueError(f"modo desconocido: {j!r} (con k = 0 solo hay {MODES})")

    def split(self, u):
        h = self._harm_part(u)
        return {"c": u - h, "h": h}

    def laplacian(self, u):
        """L_0 u = delta_0^T delta_0 u, canal a canal."""
        return graph_laplacian(u, self.neighbors, self.boundary)

    def component_laplacian(self, j, u):
        """L_j u = Pi_j L_0 Pi_j u. Con k = 0 solo hay un tipo con laplaciano: L_c = L_0
        (L_0 ya se anula en las constantes y da media cero) y L_h = 0."""
        if j == "c":
            return self.laplacian(u)
        if j == "h":
            return u * 0
        raise ValueError(f"modo desconocido: {j!r} (con k = 0 solo hay {MODES})")

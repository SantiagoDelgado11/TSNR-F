"""Capa TSNR (ec. 2): reconstrucción por modos de Hodge en el espacio nulo.

    x_hat = A^+ y + sum_{j in modes} P_N Pi_j G_j

Sin parámetros. `A x_hat = y` se cumple por construcción (si `y` está en el
rango de A), sea cual sea la salida de las cabezas.

Los modos son los de la descomposición de Hodge que se le pase: (g, c, h) para
un campo en las aristas (`TorusHodge`, k = 1) y (c, h) para una imagen
(`ScalarHodge`, k = 0).

`filters` (opcional) pone un filtro espectral en la salida de cada cabeza:

    x_hat = A^+ y + sum_j P_N h_j(T) P_N Pi_j G_j,     T = P_N L_k P_N

con h_j un polinomio de Chebyshev (`tsnr.spectral.chebfilter.ChebNullFilter`),
fijo o de coeficientes aprendibles. Los modos sin filtro usan P_N a secas, y
sin `filters` la capa es exactamente la de la ec. 2.
"""
from torch import nn

DEFAULT_MODES = ("g", "c", "h")


class TSNRLayer(nn.Module):
    def __init__(self, op, hodge, modes=None, filters=None):
        super().__init__()
        known = tuple(getattr(hodge, "modes", DEFAULT_MODES))
        modes = known if modes is None else tuple(modes)
        if not modes or any(j not in known for j in modes) or len(set(modes)) != len(modes):
            raise ValueError(f"modes debe ser un subconjunto no vacío de {known}: {modes!r}")
        self.op, self.hodge, self.modes = op, hodge, modes
        filters = dict(filters or {})
        if set(filters) - set(modes):
            raise ValueError(f"filtros de modos sin cabeza: {sorted(set(filters) - set(modes))}")
        self.filters = nn.ModuleDict(filters)

    def forward(self, y, head_outputs):
        x = self.op.pinv(y)
        for j in self.modes:
            v = self.hodge.project(j, head_outputs[j])
            x = x + (self.filters[j](v) if j in self.filters else self.op.null_proj(v))
        return x

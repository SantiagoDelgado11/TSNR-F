"""Laplacianos de grafo sobre la malla, para señales en los vértices (0-cocadenas).

    L_0 = delta_0^T delta_0 = grado - adyacencia

aplicado sobre las dos últimas dimensiones del tensor (cualquier número de
dimensiones delante: lote, canales). Dos grafos, los de GSNR (`laplacians.py`):

    neighbors = 4   aristas horizontales y verticales: el L_0 del complejo de la malla
    neighbors = 8   además las dos diagonales (`grid_8nn`)

y dos bordes: "periodic" (toro) u "open" (malla con bordes, la de una imagen).
Sin matrices: memoria O(N).

El espectro está en [0, `spectral_bound(neighbors)`]: 8 con 4 vecinos y 12 con
8 (el máximo del símbolo periódico 8 - 2 cos a - 2 cos b - 4 cos a cos b). Con
bordes abiertos el grafo tiene un subconjunto de las aristas del periódico, así
que la misma cota vale.
"""
import torch

NEIGHBORS = (4, 8)
BOUNDARIES = ("periodic", "open")
DIAGONALS = ((1, 1), (1, -1))
BOUNDS = {4: 8.0, 8: 12.0}


def spectral_bound(neighbors=4):
    """Cota superior del espectro de `graph_laplacian` con ese número de vecinos."""
    check_graph(neighbors, "periodic")
    return BOUNDS[neighbors]


def check_graph(neighbors, boundary):
    if neighbors not in NEIGHBORS:
        raise ValueError(f"número de vecinos desconocido: {neighbors!r} (opciones: {NEIGHBORS})")
    if boundary not in BOUNDARIES:
        raise ValueError(f"borde desconocido: {boundary!r} (opciones: {BOUNDARIES})")


def _open_diagonal(u, out, di, dj):
    """Suma a `out` las aristas (i, j) -> (i + di, j + dj) de la malla con bordes."""
    H, W = u.shape[-2:]
    src_i, tgt_i = slice(0, H - di), slice(di, H)
    if dj >= 0:
        src_j, tgt_j = slice(0, W - dj), slice(dj, W)
    else:
        src_j, tgt_j = slice(-dj, W), slice(0, W + dj)
    d = u[..., tgt_i, tgt_j] - u[..., src_i, src_j]
    out[..., tgt_i, tgt_j] += d
    out[..., src_i, src_j] -= d


def graph_laplacian(u, neighbors=4, boundary="periodic"):
    """L_0 u sobre las dos últimas dimensiones (grado menos vecinos)."""
    check_graph(neighbors, boundary)
    if boundary == "periodic":
        out = (4 * u - u.roll(1, -1) - u.roll(-1, -1) - u.roll(1, -2) - u.roll(-1, -2))
        if neighbors == 8:
            out = out + 4 * u
            for di in (1, -1):
                for dj in (1, -1):
                    out = out - u.roll((di, dj), (-2, -1))
        return out
    out = torch.zeros_like(u)
    dx = u[..., :, 1:] - u[..., :, :-1]
    out[..., :, 1:] += dx
    out[..., :, :-1] -= dx
    dy = u[..., 1:, :] - u[..., :-1, :]
    out[..., 1:, :] += dy
    out[..., :-1, :] -= dy
    if neighbors == 8:
        for di, dj in DIAGONALS:
            _open_diagonal(u, out, di, dj)
    return out

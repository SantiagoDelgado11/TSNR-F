"""Operadores de cofrontera en el toro H x W (malla escalonada).

Campo `u` de forma (B, 2, H, W):
  u[:, 0] = ux en aristas horizontales h(i,j): v(i,j) -> v(i,j+1)
  u[:, 1] = uy en aristas verticales   v(i,j): v(i,j) -> v(i+1,j)
Escalares en vértices (`phi`) o caras (`w`): (B, H, W). `i` es fila (dim -2),
`j` es columna (dim -1).
"""
import torch


def d0(phi):
    """Vértices -> aristas (gradiente)."""
    return torch.stack([phi.roll(-1, -1) - phi, phi.roll(-1, -2) - phi], dim=1)


def d0T(u):
    """Aristas -> vértices (menos divergencia)."""
    return u[:, 0].roll(1, -1) - u[:, 0] + u[:, 1].roll(1, -2) - u[:, 1]


def d1(u):
    """Aristas -> caras (rotacional)."""
    return u[:, 0] - u[:, 0].roll(-1, -2) + u[:, 1].roll(-1, -1) - u[:, 1]


def d1T(w):
    """Caras -> aristas."""
    return torch.stack([w - w.roll(1, -2), w.roll(1, -1) - w], dim=1)

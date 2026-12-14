"""Funciones de un operador simétrico por expansión de Chebyshev (sin matrices)."""
import math

import torch


def cheb_coeffs(h, K, lmin=0.0, lmax=8.0):
    """Coeficientes c_0..c_K de h en [lmin, lmax] (interpolación en K+1 nodos).

    h(l) ~= sum_k c_k T_k((2 l - lmax - lmin) / (lmax - lmin)).
    `h` recibe y devuelve un tensor float64.
    """
    N = K + 1
    theta = math.pi * (torch.arange(N, dtype=torch.float64) + 0.5) / N
    lam = 0.5 * (lmax + lmin) + 0.5 * (lmax - lmin) * torch.cos(theta)
    f = h(lam)
    k = torch.arange(N, dtype=torch.float64)[:, None]
    c = (2.0 / N) * (f[None, :] * torch.cos(k * theta[None, :])).sum(dim=1)
    c[0] = 0.5 * c[0]
    return c


def cheb_apply(op, x, coeffs, lmin=0.0, lmax=8.0):
    """Aplica h(T) x, con `op(v) = T v` simétrico de espectro en [lmin, lmax].

    Si `coeffs` es un tensor que pide gradiente (coeficientes aprendibles), se
    usan sus elementos como tensores y el resultado es diferenciable respecto a ellos.
    """
    if torch.is_tensor(coeffs) and coeffs.requires_grad:
        c = list(coeffs.unbind())
    else:
        c = [float(v) for v in coeffs]
    a = 2.0 / (lmax - lmin)
    b = (lmax + lmin) / (lmax - lmin)

    def S(v):  # T reescalado a [-1, 1]
        return a * op(v) - b * v

    t_prev = x
    out = c[0] * x
    if len(c) == 1:
        return out
    t = S(x)
    out = out + c[1] * t
    for ck in c[2:]:
        t_prev, t = t, 2.0 * S(t) - t_prev
        out = out + ck * t
    return out

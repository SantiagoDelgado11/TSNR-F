"""Difusión en el espacio nulo, estilo DDNM (esqueleto; docs/TSNR_como_subir_rendimiento.md, §6).

DDNM (Wang et al., 2023) muestrea de un modelo de difusión corrigiendo en cada
paso la estimación de la señal limpia para que cumpla las medidas:

    x_{0|t}     = (x_t - sqrt(1 - ab_t) eps_theta(x_t, t)) / sqrt(ab_t)
    x^_{0|t}    = A^+ y + P_N x_{0|t}            <- el rango lo fijan las medidas
    x_{t-1}     = sqrt(ab_{t-1}) x^_{0|t} + sqrt(1 - ab_{t-1} - s_t^2) eps_theta + s_t z

Solo el espacio nulo viene del prior, así que A x^_{0|t} = y en todos los pasos
y en la salida, con cualquier red (aquí, el score por componente de
`score.ComponentScore`). Es la misma estructura que la ec. 2 de TSNR con la
red sustituida por un muestreador.

Dos piezas propias de la formulación por componentes:

    hodge_noise     ruido eps = sum_j s_j Pi_j z, con un nivel s_j por componente
    diffusion_loss  error de predicción del ruido separado por componente,
                    sum_j w_j mean(|Pi_j (eps_theta - eps)|^2)

SOLO ESQUELETO: no se ha entrenado ningún modelo. Tampoco está el caso con
ruido en las medidas (DDNM+), en el que A^+ y ya no es la parte de rango de x:
con ruido, `ddnm_sample` devuelve una señal consistente con las medidas
ruidosas.
"""
import math

import torch


class NoiseSchedule:
    """Calendario lineal de DDPM: beta_t de `beta_start` a `beta_end` en `steps` pasos.

    `alpha_bar[t]` es el producto acumulado de (1 - beta), con t = 0..steps-1.
    """

    def __init__(self, steps=1000, beta_start=1e-4, beta_end=0.02):
        if steps < 1 or not 0 < beta_start <= beta_end < 1:
            raise ValueError(f"calendario no válido: steps={steps!r}, betas=({beta_start!r}, {beta_end!r})")
        self.steps = int(steps)
        betas = torch.linspace(beta_start, beta_end, self.steps, dtype=torch.float64)
        self.alpha_bar = torch.cumprod(1.0 - betas, dim=0)

    def ab(self, t, like):
        """alpha_bar de los pasos `t` (entero o tensor de enteros), con la forma (B, 1, 1, 1) de `like`."""
        t = torch.as_tensor(t, dtype=torch.long).reshape(-1)
        return self.alpha_bar[t.cpu()].to(device=like.device, dtype=like.dtype).reshape(-1, 1, 1, 1)

    def time(self, t):
        """Tiempo normalizado en [0, 1] que se le pasa a la red."""
        return torch.as_tensor(t, dtype=torch.float32) / max(self.steps - 1, 1)

    def subsequence(self, n):
        """`n` pasos equiespaciados de steps-1 a 0 (DDIM), en orden de muestreo."""
        n = self.steps if n is None else int(n)
        if not 1 <= n <= self.steps:
            raise ValueError(f"el número de pasos de muestreo debe estar entre 1 y {self.steps}: {n!r}")
        idx = torch.linspace(self.steps - 1, 0, n).round().long().tolist()
        return list(dict.fromkeys(idx))                    # sin repetidos, conservando el orden


def hodge_noise(hodge, shape, levels=None, generator=None, device=None, dtype=torch.float32):
    """Ruido Hodge-composicional: eps = sum_j s_j Pi_j z, con z blanco.

    levels : {modo: s_j}; los modos que falten llevan 1. None = ruido blanco (todos 1).
    """
    z = torch.randn(shape, generator=generator, dtype=dtype).to(device)
    if not levels:
        return z
    unknown = set(levels) - set(hodge.modes)
    if unknown:
        raise ValueError(f"niveles de modos desconocidos: {sorted(unknown)}")
    parts = hodge.split(z)
    return sum(float(levels.get(j, 1.0)) * parts[j] for j in hodge.modes)


def q_sample(x0, t, noise, schedule):
    """x_t = sqrt(ab_t) x_0 + sqrt(1 - ab_t) eps: el proceso directo."""
    ab = schedule.ab(t, x0)
    return ab.sqrt() * x0 + (1 - ab).sqrt() * noise


def diffusion_loss(score, x0, schedule, weights=None, levels=None, generator=None):
    """Pérdida de predicción del ruido, por componente de Hodge.

    sum_j w_j mean(|Pi_j (eps_theta(x_t, t) - eps)|^2), con t uniforme y eps de
    `hodge_noise(levels)`. Con w_j = 1 es el error cuadrático medio de siempre
    (los Pi_j son ortogonales y suman la identidad).
    """
    hodge = score.hodge
    t = torch.randint(0, schedule.steps, (x0.shape[0],), generator=generator)
    eps = hodge_noise(hodge, x0.shape, levels, generator, x0.device, x0.dtype)
    pred = score(q_sample(x0, t, eps, schedule), schedule.time(t))
    parts = hodge.split(pred - eps)
    weights = weights or {}
    return sum(float(weights.get(j, 1.0)) * parts[j].pow(2).mean() for j in hodge.modes)


@torch.no_grad()
def ddnm_sample(score, op, y, schedule, steps=None, eta=0.85, levels=None, generator=None, callback=None):
    """Muestra x_hat con A x_hat = y: difusión inversa con la corrección de rango de DDNM.

    score    : red eps_theta(x_t, t) (p. ej. `ComponentScore`), con t normalizado en [0, 1].
    op       : operador de medida (se usan `pinv` y `null_proj`).
    y        : medidas (B, ...).
    steps    : pasos de muestreo (subsecuencia DDIM del calendario); None = todos.
    eta      : 0 = DDIM determinista, 1 = DDPM; 0.85 es el valor de DDNM.
    levels   : niveles de ruido por componente para x_T y para el ruido de cada paso.
    callback : función (t, x^_{0|t}) llamada en cada paso, para inspeccionar la trayectoria.

    -> x^_{0|0} = A^+ y + P_N x_{0|0}: consistente con las medidas por construcción.
    """
    if not 0 <= eta <= 1:
        raise ValueError(f"eta debe estar en [0, 1]: {eta!r}")
    x_range = op.pinv(y)
    noise = lambda: hodge_noise(score.hodge, x_range.shape, levels, generator, x_range.device, x_range.dtype)
    x = noise()
    sequence = schedule.subsequence(steps)
    x0 = x_range
    for i, t in enumerate(sequence):
        ab = schedule.ab(t, x)
        eps = score(x, schedule.time(t))
        x0 = (x - (1 - ab).sqrt() * eps) / ab.sqrt()
        x0 = x_range + op.null_proj(x0)                      # el rango, de las medidas; el espacio nulo, del prior
        if callback is not None:
            callback(t, x0)
        if i + 1 == len(sequence):
            break
        ab_prev = schedule.ab(sequence[i + 1], x)
        sigma = eta * ((1 - ab_prev) / (1 - ab)).sqrt() * (1 - ab / ab_prev).sqrt()
        x = ab_prev.sqrt() * x0 + (1 - ab_prev - sigma ** 2).clamp_min(0).sqrt() * eps + sigma * noise()
    return x0

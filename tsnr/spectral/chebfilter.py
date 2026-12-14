"""Filtro polinomial sin matrices en el espacio nulo: GSNR sin autovectores.

GSNR restringe la corrección de la red a los modos nulos más suaves de un
grafo: x_hat = A^+ y + S^T S G, con S los `p` primeros autovectores de
T = P_N L P_N. S^T S es una función de T, el escalón 1[lambda <= tau] sobre
ker A, y calcularla exige autodescomponer una matriz n x n. Aquí esa función se
sustituye por un polinomio de Chebyshev de T:

    F = P_N h(T) P_N,      T = P_N L P_N

que se aplica con `degree` productos por T, sin formar ninguna matriz: memoria
O(N), y el mismo coste que la capa de TSNR. Es el baseline GSNR-Chebyshev
(docs/TSNR_como_subir_rendimiento.md, §8): x_hat = A^+ y + F G.

`h` (filtros de `FILTERS`), como función del autovalor lambda de T en [0, lmax]:

    heat      exp(-tau * lambda)                       pasa lo suave, atenúa lo rugoso
    step      1 / (1 + exp((lambda - cutoff) / width)) el escalón de GSNR, suavizado
    identity  1                                        F = P_N: la red de espacio nulo sin filtro

`laplacian` es una función v -> L v con espectro en [0, lmax]: el L_0 de un
grafo (`tsnr.complex.graph`), el L_1 de Hodge, o la identidad. Con L = I,
T = P_N y F = h(1) P_N: es el primer peldaño de la escalera de ablación
L = I -> L_0 (4 vecinos) -> L_0 (8 vecinos), con la misma implementación.

El corte del escalón se puede dar a mano o calibrar (`calibrate_cutoff`) para
que el filtro deje pasar la misma fracción `p` del espacio nulo que la S de
GSNR: tr(F) / tr(P_N) = p. La traza se estima con vectores de Rademacher, sin
autovalores, así que la calibración también es sin matrices.

Con `learnable=True` los coeficientes de Chebyshev son parámetros (§7): la
forma del filtro se aprende con el resto de la red, partiendo de `h`.

Filtro por tipo (`laplacian="component"`, el TSNR propuesto). Cada cabeza j de
TSNR lleva el suyo, sobre la parte del laplaciano que ve su tipo:

    x_hat = A^+ y + sum_j P_N h_j(T_j) Pi_j G_j,      T_j = P_N Pi_j L_k Pi_j P_N

con L_g = d0 d0^T y L_c = d1^T d1 en las aristas (k = 1). Mientras todas las
cabezas pasan por el mismo P_N, la suma se junta en una sola (P_N G') y TSNR es
una red de espacio nulo; con un h_j(T_j) distinto por tipo ya no se puede
juntar. P_N h(T_j) v = P_N h(T_j) P_N v (T_j empieza y acaba en P_N), así que
es la misma clase `ChebNullFilter` con otro laplaciano. Con k = 0 solo hay un
tipo con laplaciano (L_c = L_0): el filtro es el de GSNR-Chebyshev, y GSNR
queda como el caso de un solo tipo.
"""
import copy

import torch
from torch import nn

from tsnr.spectral.chebyshev import cheb_apply, cheb_coeffs

FILTERS = ("heat", "step", "identity")
LAPLACIANS = ("graph", "identity", "component")


def filter_function(kind="heat", tau=0.5, cutoff=2.0, width=0.5):
    """h(lambda) del filtro `kind`; recibe y devuelve un tensor float64."""
    if kind == "heat":
        if tau < 0:
            raise ValueError(f"tau no puede ser negativo: {tau!r}")
        return lambda lam: torch.exp(-tau * lam)
    if kind == "step":
        if width <= 0:
            raise ValueError(f"width debe ser positivo: {width!r}")
        return lambda lam: torch.sigmoid(-(lam - cutoff) / width)
    if kind == "identity":
        return lambda lam: torch.ones_like(lam)
    raise ValueError(f"filtro desconocido: {kind!r} (opciones: {FILTERS})")


def cheb_eval(coeffs, lam, lmin=0.0, lmax=8.0):
    """Valor del polinomio sum_k c_k T_k en los puntos `lam` (recurrencia de Clenshaw directa)."""
    s = (2.0 * lam - lmax - lmin) / (lmax - lmin)
    t_prev, t = torch.ones_like(s), s
    out = coeffs[0] * t_prev
    for k in range(1, len(coeffs)):
        out = out + coeffs[k] * t
        t_prev, t = t, 2.0 * s * t - t_prev
    return out


class ChebNullFilter(nn.Module):
    """F v = P_N h(T) P_N v, con T = P_N L P_N y h un polinomio de Chebyshev.

    op        : operador de medida (se usa su `null_proj`).
    laplacian : función v -> L v, simétrica y con espectro en [0, lmax]; None = identidad.
    lmax      : cota del espectro de L (y por tanto del de T).
    h         : función del filtro (ver `filter_function`); por defecto, exp(-lambda / 2).
    degree    : grado del polinomio.
    learnable : si es True, los coeficientes son parámetros entrenables.

    La salida está siempre en ker A (hasta el corte del desenfoque), así que
    A (A^+ y + F G) = y sea cual sea G y sean cuales sean los coeficientes.
    """

    def __init__(self, op, laplacian=None, lmax=8.0, h=None, degree=20, learnable=False):
        super().__init__()
        if int(degree) != degree or degree < 0:
            raise ValueError(f"degree debe ser un entero no negativo: {degree!r}")
        self.op, self.laplacian = op, laplacian
        self.lmax = 1.0 if laplacian is None else float(lmax)          # T = P_N: espectro en {0, 1}
        self.degree, self.learnable = int(degree), bool(learnable)
        coeffs = cheb_coeffs(h or filter_function(), self.degree, 0.0, self.lmax)
        if self.learnable:
            self.coeffs = nn.Parameter(coeffs.to(torch.float32))
        else:
            self.register_buffer("coeffs", coeffs)      # se guardan con el modelo: el filtro entrenado, a cualquier tamaño

    def T(self, v):
        """T v = P_N L P_N v."""
        w = self.op.null_proj(v)
        return self.op.null_proj(w if self.laplacian is None else self.laplacian(w))

    def forward(self, v):
        w = self.op.null_proj(v)
        return self.op.null_proj(cheb_apply(self.T, w, self.coeffs, 0.0, self.lmax))

    @torch.no_grad()
    def response(self, lam):
        """h(lambda) del polinomio actual, en float64."""
        lam = torch.as_tensor(lam, dtype=torch.float64)
        return cheb_eval(self.coeffs.detach().double().cpu(), lam, 0.0, self.lmax)

    @torch.no_grad()
    def effective_p(self, shape, probes=16, seed=0):
        """tr(F) / tr(P_N): la fracción del espacio nulo que deja pasar el filtro
        (el `p` de GSNR), estimada con vectores de Rademacher (Hutchinson).

        shape: forma (C, H, W) de la señal.
        """
        device = next(self.op.buffers(), self.coeffs).device
        gen = torch.Generator().manual_seed(seed)
        z = (torch.randint(0, 2, (probes, *shape), generator=gen) * 2 - 1).to(device=device, dtype=torch.float32)
        null = float((z * self.op.null_proj(z)).sum())
        return float((z * self.forward(z)).sum()) / max(null, 1e-12)


@torch.no_grad()
def calibrate_cutoff(op, laplacian, lmax, p, shape, width=0.5, degree=20, probes=8, iters=14, seed=0, project=None):
    """Corte del filtro `step` con el que deja pasar la fracción `p` del espacio nulo:
    tr(F) / tr(P_N) = p, el `p` de GSNR.

    `project`: función z -> Pi_j z. Con ella la fracción se mide sobre lo que una cabeza de tipo j
    puede poner en el espacio nulo, tr(Pi_j F Pi_j) / tr(Pi_j P_N Pi_j): es la calibración de un
    filtro por tipo, que solo ve vectores P_N Pi_j G.

    Bisección sobre el corte (la fracción crece con él), con la traza estimada
    por Hutchinson sobre `probes` vectores fijos. Se hace en CPU y float64 con
    una copia del operador, para que el resultado no dependa del dispositivo.
    El corte depende del operador y del tamaño de la imagen; los coeficientes
    del filtro se guardan con el modelo, así que al evaluar una corrida a otra
    resolución se usa el filtro con el que se entrenó, no uno recalibrado.

    shape: forma (C, H, W) de la señal.
    """
    if not 0 < p <= 1:
        raise ValueError(f"p debe estar en (0, 1]: {p!r}")
    op = copy.deepcopy(op).cpu().double()
    lmax = 1.0 if laplacian is None else float(lmax)
    gen = torch.Generator().manual_seed(seed)
    z = (torch.randint(0, 2, (probes, *shape), generator=gen) * 2 - 1).double()
    if project is not None:
        z = project(z)
    null = float((z * op.null_proj(z)).sum())
    lo, hi = -4 * width, lmax + 4 * width                 # en los extremos el filtro es ~0 y ~1
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        filt = ChebNullFilter(op, laplacian, lmax, filter_function("step", cutoff=mid, width=width), degree)
        if float((z * filt(z)).sum()) / max(null, 1e-12) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def build_filter(op, hodge, laplacian="graph", kind="heat", tau=0.5, cutoff="auto", width=0.5, degree=20,
                 learnable=False, p=0.5, shape=None, mode=None):
    """`ChebNullFilter` sobre el laplaciano de la descomposición de Hodge `hodge`
    (L_0 del grafo con k = 0, L_1 con k = 1), sobre la identidad o, con
    `laplacian="component"`, sobre la parte del laplaciano del tipo `mode`
    (L_j = Pi_j L Pi_j, `hodge.component_laplacian`): el filtro de la cabeza j.

    Con `kind="step"` y `cutoff="auto"` el corte se calibra para dejar pasar la
    fracción `p` del espacio nulo (`calibrate_cutoff`), y hace falta `shape`,
    la forma (C, H, W) de la señal. En un filtro por tipo esa fracción se mide
    sobre lo que la cabeza j puede poner en el espacio nulo, así que cada tipo
    sale con su propio corte.
    """
    if laplacian not in LAPLACIANS:
        raise ValueError(f"laplaciano desconocido: {laplacian!r} (opciones: {LAPLACIANS})")
    project = None
    if laplacian == "component":
        if mode not in getattr(hodge, "modes", ()):
            raise ValueError(f"el laplaciano por tipo necesita el tipo de la cabeza (uno de "
                             f"{getattr(hodge, 'modes', ())}): {mode!r}")
        lap, lmax = (lambda v, j=mode: hodge.component_laplacian(j, v)), hodge.lmax
        on_cpu = copy.deepcopy(hodge).cpu()                 # la calibración va en CPU
        project = lambda z, j=mode: on_cpu.project(j, z)
    else:
        lap, lmax = (None, 1.0) if laplacian == "identity" else (hodge.laplacian, hodge.lmax)
    if kind == "step" and cutoff == "auto":
        if shape is None:
            raise ValueError("calibrar el corte (cutoff='auto') necesita la forma (C, H, W) de la señal")
        cutoff = calibrate_cutoff(op, lap, lmax, p, shape, width, degree, project=project)
    h = filter_function(kind, tau, cutoff, width)
    filt = ChebNullFilter(op, lap, lmax, h, degree, learnable)
    filt.cutoff = float(cutoff) if kind == "step" else None
    return filt

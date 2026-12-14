"""Proyección sobre ker A ∩ C, con C un subespacio de modos de Hodge.

Si la máscara es la misma en las dos componentes, P_N conmuta con los
proyectores de Hodge y P_N Pi_C ya es el proyector ortogonal sobre ker A ∩ C.
Con una máscara por componente no conmutan: P_N Pi_C no es un proyector (su
salida no está en C) y sobrestima lo que queda sin determinar. Lo que las
medidas dejan libre dentro de C es exactamente ker A ∩ C.

Aquí se calcula sin matrices densas, por gradiente conjugado sobre las
ecuaciones normales de A Pi_C:

    consistent(y) = (A Pi_C)^+ y     campo de C de norma mínima con A x = y
    project(v)    = Pi_C v - consistent(A Pi_C v) = P_{ker A ∩ C} v

Para x en C con y = A x:  x - consistent(y) = project(x), es decir, el error
de la mejor reconstrucción lineal que solo sabe «x está en C» es la parte de x
en ker A ∩ C.

`alternating` (von Neumann, (P_N Pi_C)^k) converge al mismo proyector, pero
despacio cuando los dos subespacios forman ángulos pequeños; queda como
comprobación.
"""
import torch

SOLENOIDAL = ("c", "h")


def _dot(a, b):
    return (a * b).sum(dim=(1, 2, 3), keepdim=True)


def conjugate_gradient(apply, b, iters=1000, tol=1e-12):
    """Resuelve M w = b por lotes, con M simétrica semidefinida positiva y b en
    su imagen. Parte de w = 0, así que converge a la solución de norma mínima.

    Cada muestra del lote (primera dimensión) lleva sus propios pasos y se
    detiene cuando su residuo relativo baja de `tol`.
    -> (w, iteraciones usadas, residuo relativo máximo)
    """
    tiny = torch.finfo(b.dtype).tiny
    w = torch.zeros_like(b)
    r, p = b.clone(), b.clone()
    rs = _dot(r, r)
    b2 = rs.clone()
    used = 0
    for used in range(1, iters + 1):
        active = rs > tol ** 2 * b2
        if not bool(active.any()):
            used -= 1
            break
        Mp = apply(p)
        alpha = torch.where(active, rs / _dot(p, Mp).clamp_min(tiny), torch.zeros_like(rs))
        w = w + alpha * p
        r = r - alpha * Mp
        rs_new = _dot(r, r)
        beta = torch.where(active, rs_new / rs.clamp_min(tiny), torch.zeros_like(rs))
        p = r + beta * p
        rs = rs_new
    residual = float((rs / b2.clamp_min(tiny)).sqrt().max()) if b.numel() else 0.0
    return w, used, residual


class HodgeNullIntersection:
    """Proyector ortogonal sobre ker A ∩ C, C = suma de los modos `modes`.

    op    : operador de medida (forward, adjoint, null_proj).
    hodge : descomposición de Hodge (project).
    modes : modos de Hodge de C; por defecto el subespacio solenoidal (c y h).

    Tras cada llamada, `iterations` y `residual` guardan lo que usó el
    gradiente conjugado.
    """

    def __init__(self, op, hodge, modes=SOLENOIDAL, iters=1000, tol=1e-12):
        self.op, self.hodge, self.modes = op, hodge, tuple(modes)
        self.iters, self.tol = iters, tol
        self.iterations, self.residual = 0, 0.0

    def sub(self, u):
        """Pi_C u."""
        return sum(self.hodge.project(j, u) for j in self.modes)

    def _normal(self, w):
        """Pi_C A^T A Pi_C w."""
        return self.sub(self.op.adjoint(self.op(self.sub(w))))

    def consistent(self, y):
        """Campo de C de norma mínima que explica las medidas `y` (mínimos cuadrados)."""
        w, self.iterations, self.residual = conjugate_gradient(self._normal, self.sub(self.op.adjoint(y)),
                                                               self.iters, self.tol)
        return self.sub(w)

    def project(self, v):
        """P_{ker A ∩ C} v."""
        vc = self.sub(v)
        return vc - self.consistent(self.op(vc))

    def product(self, v):
        """P_N Pi_C v: coincide con `project` solo si P_N y Pi_C conmutan."""
        return self.op.null_proj(self.sub(v))

    def alternating(self, v, iters=100):
        """Proyecciones alternadas: (Pi_C P_N)^iters Pi_C v -> P_{ker A ∩ C} v."""
        v = self.sub(v)
        for _ in range(iters):
            v = self.sub(self.op.null_proj(v))
        return v


def mode_visibility(mask, hodge, mode="c"):
    """Mapa booleano (H, W): frecuencias cuyo modo de Hodge `mode` ("g" o "c")
    queda determinado por las medidas.

    En cada frecuencia k != 0 el modo gradiente es proporcional a (dx, dy) y el
    rotacional a (-conj(dy), conj(dx)), con dx, dy los símbolos de d0. Basta
    medir una componente en la que el modo no se anule. En k = 0 no hay modo
    gradiente ni rotacional (esa frecuencia es la parte armónica).

    El subespacio del modo tiene una dimensión real por frecuencia k != 0, así
    que dim(ker A ∩ ran Pi_mode) = nº de frecuencias k != 0 no visibles.
    """
    mask = torch.as_tensor(mask) != 0
    mx, my = (mask, mask) if mask.ndim == 2 else (mask[0], mask[1])
    nx, ny = hodge.dx.abs() > 1e-12, hodge.dy.abs() > 1e-12        # (1, W) y (H, 1)
    nx, ny = nx.expand(mx.shape).to(mx.device), ny.expand(mx.shape).to(mx.device)
    if mode == "g":
        return (mx & nx) | (my & ny)
    if mode == "c":
        return (mx & ny) | (my & nx)
    raise ValueError(f"modo sin mapa de visibilidad: {mode!r}")


def recoverable_fraction(mask, hodge, mode="c"):
    """Fracción de las frecuencias k != 0 cuyo modo `mode` determinan las medidas."""
    visible = mode_visibility(mask, hodge, mode)
    return float(visible.sum()) / (visible.numel() - 1)

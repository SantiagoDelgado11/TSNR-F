"""PnP-PGD: el algoritmo iterativo de GSNR (`algos_dinv.py`), sin matrices.

GSNR no reconstruye en un paso. La predicción de su red entra como un término
más de un descenso de gradiente proximal en el que un denoiser hace de operador
proximal (plug-and-play):

    u       = x_k - tau [ A^T (A x_k - y) + gamma (Q x_k - n) ] - gamma_g B x_k / |B x_k|
    x_{k+1} = D(u)

    A^T (A x - y)   gradiente de 1/2 |A x - y|^2: las medidas
    Q x - n         gradiente de 1/2 |Q x - n|^2: lo que la red predice del espacio nulo.
                    n es esa predicción (x_hat - A^+ y del método en un paso) y Q el proyector
                    sobre el subespacio donde vive: S^T S en GSNR (|S x - S G|^2, su `NPN_PGD`)
                    y P_N en TSNR
    B = L P_N L     regularizador de grafo de GSNR: un paso de longitud fija gamma_g, sin tau
    D               denoiser
    tau             alpha / |A^T A|, con alpha = 1.5 en GSNR

Sin el término de la red ni el de grafo es el PnP-PGD de siempre (su `MyPGD`).
A diferencia de la ec. 2, la salida no cumple A x = y: el denoiser también toca
el rango, que es por donde se quita el ruido de las medidas.
"""
import torch

from tsnr.metrics import norm

EPS = 1e-12


@torch.no_grad()
def operator_norm(op, shape, iters=200, tol=1e-4, seed=0, device=None, dtype=torch.float32):
    """Mayor autovalor de A^T A (la norma espectral de A al cuadrado) por el método de la potencia.

    shape : forma de una señal sin el lote, (C, H, W). Es el `compute_norm` de deepinv.
    """
    x = torch.randn(1, *shape, generator=torch.Generator().manual_seed(seed), dtype=dtype).to(device)
    x = x / torch.linalg.vector_norm(x)
    value = 0.0
    for _ in range(iters):
        z = op.adjoint(op(x))
        previous, value = value, float((x * z).sum())
        size = float(torch.linalg.vector_norm(z))
        if size < EPS or abs(value - previous) <= tol * value:
            break
        x = z / size
    return value


@torch.no_grad()
def pnp_pgd(op, y, x0, denoiser, step, iters=800, project=None, target=None, gamma=0.1, laplacian=None,
            gamma_graph=0.1, callback=None):
    """`iters` iteraciones de PnP-PGD desde `x0` -> x (ver la fórmula del módulo).

    denoiser : función x -> D(x).
    step     : tau.
    project, target : Q y n del término de la red; sin ellos no hay término (PnP-PGD a secas).
    laplacian : función x -> L x del regularizador de grafo; sin ella (o con gamma_graph = 0) no lo hay.
    callback : función (k, x_k) llamada con k = 0 (x0) y tras cada iteración.
    """
    if (project is None) != (target is None):
        raise ValueError("el término de la red necesita el proyector y la predicción: project y target")
    x = x0
    if callback is not None:
        callback(0, x)
    for k in range(1, iters + 1):
        grad = op.adjoint(op(x) - y)
        if project is not None and gamma:
            grad = grad + gamma * (project(x) - target)
        u = x - step * grad
        if laplacian is not None and gamma_graph:
            b = laplacian(op.null_proj(laplacian(x)))
            u = u - gamma_graph * b / norm(b).clamp_min(EPS).reshape(-1, *[1] * (b.ndim - 1))
        x = denoiser(u)
        if callback is not None:
            callback(k, x)
    return x

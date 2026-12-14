"""Oráculo de los modelos directos de GSNR: matrices densas en numpy, por bucles.

Cada matriz se construye elemento a elemento desde su definición en GSNR, sin
usar nada de `tsnr/`:

    blur_matrix          deblurring: convolución periódica con el núcleo
                         `gaussian_blur(sigma)` (deepinv.physics.BlurFFT)
    downsampling_matrix  super-resolución: `downsampling_matrix_torch`
    hadamard             compressed sensing: la recursión de `SPC_UTILS_PredCov.hadamard`
    grid_laplacian       laplaciano de grafo de 4 vecinos (D - W)

Todas actúan sobre una componente aplanada por filas; `per_component` las
lleva al vector denso del campo, [ux (fila-mayor), uy (fila-mayor)].
"""
import math

import numpy as np

RCOND = 1e-10


def gaussian_kernel(sigma):
    """Núcleo de `gaussian_blur(sigma)`: lado 2c + 1, c = int(sigma / 0.3 + 1), suma 1."""
    c = int(sigma / 0.3 + 1)
    k = np.zeros((2 * c + 1, 2 * c + 1))
    for a in range(2 * c + 1):
        for b in range(2 * c + 1):
            k[a, b] = math.exp(-(((a - c) / sigma) ** 2 + ((b - c) / sigma) ** 2) / 2.0)
    return k / k.sum()


def blur_matrix(H, W, sigma):
    """(HW x HW): y(i, j) = sum_{a,b} k(a, b) x(i + a - c, j + b - c), índices periódicos."""
    k = gaussian_kernel(sigma)
    c = k.shape[0] // 2
    M = np.zeros((H * W, H * W))
    for i in range(H):
        for j in range(W):
            for a in range(k.shape[0]):
                for b in range(k.shape[1]):
                    M[i * W + j, ((i + a - c) % H) * W + (j + b - c) % W] += k[a, b]
    return M


def downsampling_matrix(H, W, s, mode="average"):
    """(HW / s^2 x HW): media de cada bloque s x s, o su esquina ("decimate")."""
    h, w = H // s, W // s
    M = np.zeros((h * w, H * W))
    for i in range(h):
        for j in range(w):
            if mode == "decimate":
                M[i * w + j, (i * s) * W + j * s] = 1.0
            else:
                for a in range(s):
                    for b in range(s):
                        M[i * w + j, (i * s + a) * W + (j * s + b)] = 1.0 / (s * s)
    return M


def hadamard(n):
    """Matriz de Hadamard de Sylvester de orden n (potencia de 2), entradas ±1."""
    if n == 1:
        return np.array([[1.0]])
    h = hadamard(n // 2)
    return np.block([[h, h], [h, -h]])


def grid_laplacian(H, W, periodic=True):
    """(HW x HW): D - W del grafo de 4 vecinos, en el toro o con bordes."""
    L = np.zeros((H * W, H * W))
    for i in range(H):
        for j in range(W):
            for di, dj in ((0, 1), (1, 0), (0, -1), (-1, 0)):
                a, b = i + di, j + dj
                if periodic:
                    a, b = a % H, b % W
                elif not (0 <= a < H and 0 <= b < W):
                    continue
                L[i * W + j, i * W + j] += 1.0
                L[i * W + j, a * W + b] -= 1.0
    return L


def per_component(M):
    """La misma matriz en las dos componentes del campo: diag(M, M)."""
    return np.kron(np.eye(2), M)


def null_projector(A, rcond=RCOND):
    """I - A^+ A, con la pseudoinversa truncada en rcond * (mayor valor singular)."""
    return np.eye(A.shape[1]) - np.linalg.pinv(A, rcond=rcond) @ A

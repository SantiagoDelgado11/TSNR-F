"""Oráculo de TSNR: referencia densa en numpy, exacta en mallas pequeñas.

Todo se construye arista por arista desde las convenciones de la
especificación, sin usar nada de `tsnr/`: matrices de incidencia por bucles,
proyectores de Hodge por pinv y autodescomposición, DFT explícita, y a partir
de ahí el proyector al espacio nulo, la capa de la ec. 2, la pérdida, el
regularizador y los diagnósticos de acoplamiento. Cada operador de `tsnr/` se
compara contra esto en 16 x 16 (y la capa también en 32 x 32).

Orden del vector denso: u.reshape(-1) = [ux (fila-mayor), uy (fila-mayor)].
Las máscaras son (H, W) (la misma en ambas componentes) o (2, H, W) (una por
componente).
"""
import numpy as np

RCOND = 1e-10


def _idx(i, j, H, W):
    return (i % H) * W + (j % W)


def incidence(H, W):
    """D0 (aristas x vértices) y D1 (caras x aristas)."""
    N = H * W
    D0 = np.zeros((2 * N, N))
    D1 = np.zeros((N, 2 * N))
    for i in range(H):
        for j in range(W):
            p = _idx(i, j, H, W)
            # h(i,j): v(i,j) -> v(i,j+1)
            D0[p, _idx(i, j + 1, H, W)] += 1
            D0[p, p] -= 1
            # v(i,j): v(i,j) -> v(i+1,j)
            D0[N + p, _idx(i + 1, j, H, W)] += 1
            D0[N + p, p] -= 1
            # frontera de la cara (i,j): h(i,j) + v(i,j+1) - h(i+1,j) - v(i,j)
            D1[p, p] += 1
            D1[p, N + _idx(i, j + 1, H, W)] += 1
            D1[p, _idx(i + 1, j, H, W)] -= 1
            D1[p, N + p] -= 1
    return D0, D1


def hodge_laplacian(H, W):
    D0, D1 = incidence(H, W)
    return D0 @ D0.T + D1.T @ D1


def hodge_projectors(H, W):
    """Pi_g, Pi_c por pinv; Pi_h desde el núcleo de L_1 (independiente)."""
    D0, D1 = incidence(H, W)
    Pg = D0 @ np.linalg.pinv(D0, rcond=RCOND)
    Pc = D1.T @ np.linalg.pinv(D1.T, rcond=RCOND)
    lam, V = np.linalg.eigh(D0 @ D0.T + D1.T @ D1)
    Vh = V[:, lam < 1e-9]
    return {"g": Pg, "c": Pc, "h": Vh @ Vh.T}


def kspace_matrix(mask):
    """A complejo (2N x 2N): diag(mask) * DFT2 ortonormal, por componente."""
    mask = np.asarray(mask, dtype=float)
    mx, my = (mask, mask) if mask.ndim == 2 else (mask[0], mask[1])
    H, W = mx.shape
    Fy = np.exp(-2j * np.pi * np.outer(np.arange(H), np.arange(H)) / H) / np.sqrt(H)
    Fx = np.exp(-2j * np.pi * np.outer(np.arange(W), np.arange(W)) / W) / np.sqrt(W)
    F = np.kron(Fy, Fx)
    Z = np.zeros_like(F)
    return np.block([[mx.reshape(-1, 1) * F, Z], [Z, my.reshape(-1, 1) * F]])


def realify(A):
    """Operador real-lineal equivalente: x -> [Re(Ax); Im(Ax)]."""
    return np.vstack([A.real, A.imag])


def kspace_gram(mask):
    """A^T A como matriz real (2N x 2N)."""
    Ar = realify(kspace_matrix(mask))
    return Ar.T @ Ar


def null_projector(mask):
    """P_N = I - A^+ A (A^+ A = A^T A con FFT ortonormal y máscara hermítica)."""
    G = kspace_gram(mask)
    return np.eye(G.shape[0]) - G


def tsnr_layer(mask, x, heads, modes=("g", "c", "h")):
    """Ec. 2: x_hat = A^+ A x + sum_j P_N Pi_j heads[j], con vectores densos (B, 2N)."""
    H, W = np.asarray(mask).shape[-2:]
    G, P = kspace_gram(mask), hodge_projectors(H, W)
    PN = np.eye(G.shape[0]) - G
    out = x @ G.T
    for j in modes:
        out = out + heads[j] @ (PN @ P[j]).T
    return out


def hodge_null_loss(mask, x_hat, x, weights=None):
    """sum_j w_j * mean(|P_N Pi_j (x_hat - x)|^2), media sobre todas las entradas."""
    H, W = np.asarray(mask).shape[-2:]
    PN, P = null_projector(mask), hodge_projectors(H, W)
    weights = {"g": 1.0, "c": 1.0, "h": 1.0} if weights is None else weights
    e = x_hat - x
    return sum(w * np.mean((e @ (PN @ P[j]).T) ** 2) for j, w in weights.items())


def smooth_reg(mask, x_hat, h, modes=("g", "c")):
    """sum_j mean(v_j * P_N h_j(T) P_N v_j), v_j = Pi_j x_hat, T = P_N L_1 P_N.

    `h` es un dict {modo: función de numpy}; h(T) se calcula por autodescomposición.
    """
    H, W = np.asarray(mask).shape[-2:]
    PN, P = null_projector(mask), hodge_projectors(H, W)
    T = PN @ hodge_laplacian(H, W) @ PN
    lam, V = np.linalg.eigh(0.5 * (T + T.T))
    total = 0.0
    for j in modes:
        hT = (V * h[j](np.clip(lam, 0.0, None))) @ V.T
        v = x_hat @ P[j].T
        total += np.mean(v * (v @ (PN @ hT @ PN).T))
    return total


def coupling(mask, tol=1e-8):
    """mu, kappa (norma de operador y traza) y dimensiones de mezcla por modo."""
    H, W = np.asarray(mask).shape[-2:]
    PN, P = null_projector(mask), hodge_projectors(H, W)
    n, dim_null = PN.shape[0], int(round(np.trace(PN)))
    out, total = {"n_edges": n, "dim_null": dim_null, "modes": {}}, 0
    for j, Pj in P.items():
        comm, M = PN @ Pj - Pj @ PN, Pj @ PN @ Pj
        dim_nj = int((np.linalg.svd(Pj @ PN, compute_uv=False) > 1 - tol).sum())
        total += dim_nj
        out["modes"][j] = {"mu_op": np.linalg.norm(comm, 2), "mu_tr": np.sum(comm ** 2) / n,
                           "kappa_op": np.linalg.norm(M, 2), "kappa_tr": np.trace(M) / np.trace(Pj),
                           "dim_null_mode": dim_nj}
    out["dim_mix"] = dim_null - total
    out["mix_fraction"] = out["dim_mix"] / dim_null
    return out


def subspace_projector(H, W, modes):
    """Proyector sobre la suma de los modos de Hodge `modes`."""
    P = hodge_projectors(H, W)
    return sum(P[j] for j in modes)


def intersection_projector(mask, modes=("c", "h"), tol=1e-8):
    """Proyector ortogonal sobre ker A ∩ C, C = suma de los modos `modes`.

    Los vectores de la intersección son los autovectores de Pi_C P_N Pi_C con
    autovalor 1.
    """
    H, W = np.asarray(mask).shape[-2:]
    PN, PC = null_projector(mask), subspace_projector(H, W, modes)
    M = PC @ PN @ PC
    lam, V = np.linalg.eigh(0.5 * (M + M.T))
    Vi = V[:, lam > 1 - tol]
    return Vi @ Vi.T

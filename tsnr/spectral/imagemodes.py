"""S de GSNR para imágenes (k = 0): modos nulos más suaves del grafo, canal a canal.

Lo mismo que `graphmodes.GraphNullModes` (autovectores de T = P_N L P_N dentro
de ker A, los `p` más suaves), para una imagen de C canales. En GSNR el
laplaciano es L = I_C (x) L_malla; si además el operador de medida no mezcla
canales (super-resolución, desenfoque y Hadamard actúan igual en cada uno; el
mosaico de Bayer es una máscara, distinta por canal pero diagonal), T es
diagonal por bloques y la autodescomposición de C HW x C HW se parte en C de
HW x HW. El corte `p` se aplica al espectro conjunto, así que el subespacio es
el mismo que saldría de la matriz entera.

Sigue siendo una matriz densa por canal (HW x HW). A 64 x 64 (4 096) cabe en
cualquier equipo. A 128 x 128 (16 384) cada matriz son 2 GB en float64: la
autodescomposición pide unos 17 GB de RAM y varios minutos de CPU por canal
distinto, así que solo se hace si se sube el límite a propósito (`max_dense`,
`gsnr.max_pixels` en la configuración). El coste crece como (HW)^3: para ir
más allá está el filtro polinomial sin matrices de `tsnr.spectral.chebfilter`
(GSNR-Chebyshev).

Con p = 1 no hace falta nada de eso: S es una base ortonormal de todo ker A y
S^T S = P_N, sea cual sea el grafo. `FullNullModes` es esa S sin matrices.
"""
import torch

from tsnr.complex.graph import graph_laplacian, spectral_bound
from tsnr.operators.base import LinearOperator

MAX_DENSE = 8192          # lado máximo HW de la autodescomposición densa por canal, si no se pide otro


@torch.no_grad()
def channel_null_spectrum(op, shape, channels, neighbors=4, boundary="open", chunk=1024, max_dense=None):
    """Autodescomposición de T = P_N L P_N restringida a ker A, canal a canal.

    -> lista de C pares (lam, V): autovalores crecientes (q_c,) y autovectores
    en filas (q_c, HW), ortonormales y contenidos en ker A. En float64 y CPU.
    Falla si el operador mezcla canales (P_N no es diagonal por bloques) o si
    HW pasa de `max_dense` (por defecto `MAX_DENSE`).

    Solo se guardan matrices de HW x HW (P_N, P_N L y T): el laplaciano se
    aplica sin matriz, fila a fila de P_N. El pico de RAM medido es de unas
    8 matrices de HW x HW en float64 (5,4 GB con HW = 9 216).
    """
    H, W = shape
    n = H * W
    limit = MAX_DENSE if max_dense is None else max_dense
    if n > limit:
        raise ValueError(
            f"la S densa de GSNR necesita autodescomponer una matriz de {n} x {n} por canal: unos "
            f"{8 * 8 * n * n / 2**30:.0f} GB de RAM y un coste que crece como el cubo de {n}. Si el equipo lo "
            f"aguanta, sube el límite ({limit}) con gsnr.max_pixels={n}; si no, usa el filtro sin matrices "
            f"(method: GC, GSNR-Chebyshev)")
    device = next(op.buffers(), torch.zeros(1)).device
    lmax = spectral_bound(neighbors)
    out, done = [], []
    for c in range(channels):
        PN = torch.empty(n, n, dtype=torch.float64)
        for s in range(0, n, chunk):
            k = min(chunk, n - s)
            block = torch.zeros(k, n, dtype=torch.float64)
            block[torch.arange(k), torch.arange(s, s + k)] = 1.0
            basis = torch.zeros(k, channels, H, W, dtype=torch.float64)
            basis[:, c] = block.reshape(k, H, W)
            P = op.null_proj(basis.to(device)).cpu().double()
            others = [j for j in range(channels) if j != c]
            if others and float(P[:, others].abs().max()) > 1e-9:
                raise ValueError("el operador mezcla canales: la S por canal no vale para él")
            PN[s:s + k] = P[:, c].reshape(k, n)
        PN = (PN + PN.T).mul_(0.5)
        same = next((j for j, Q in done if torch.equal(Q, PN)), None)
        if same is not None:                      # mismo operador en este canal: se reutiliza
            out.append(out[same])
            continue
        PL = torch.empty(n, n, dtype=torch.float64)                # P_N L: L aplicado a cada fila de P_N
        for s in range(0, n, chunk):
            PL[s:s + chunk] = graph_laplacian(PN[s:s + chunk].reshape(-1, H, W), neighbors, boundary).reshape(-1, n)
        M = PL @ PN                                                # T = P_N L P_N
        del PL
        # Fuera de ker A se suma una constante mayor que todo el espectro de L
        # (como en `graphmodes.null_spectrum`): los autovectores del rango quedan al final.
        M.add_(PN, alpha=-2 * lmax)
        M.diagonal().add_(2 * lmax)
        M = (M + M.T).mul_(0.5)
        lam, V = torch.linalg.eigh(M)
        del M
        q = int(round(float(torch.trace(PN))))
        out.append((lam[:q].clamp_min(0.0), V[:, :q].T.contiguous()))
        del V
        done.append((c, PN))
    return out


class ChannelNullModes(LinearOperator):
    """Coeficientes de una imagen (B, C, H, W) en los modos nulos más suaves del grafo.

    op        : operador de medida (se usa su `null_proj`); no debe mezclar canales.
    shape     : (H, W).
    channels  : C.
    p         : fracción de los modos nulos (de todos los canales juntos) que se conserva.
    neighbors : 4 u 8 vecinos (`grid_4nn` / `grid_8nn` de GSNR).
    boundary  : "open" (imagen con bordes, como GSNR) o "periodic".
    spectrum  : resultado de `channel_null_spectrum`, para no repetirla.
    max_dense : mayor HW que se acepta autodescomponer (por defecto `MAX_DENSE`).

    `forward` = S x -> (B, rank);  `adjoint` = S^T c -> imagen (B, C, H, W).
    S S^T = I y S^T S (`project`) es el proyector ortogonal sobre el subespacio
    elegido, dentro de ker A. Los autovalores empatados en el corte entran
    todos: `p_eff` es la fracción usada y `rank` su dimensión.
    """

    def __init__(self, op, shape, channels, p, neighbors=4, boundary="open", dtype=torch.float32, spectrum=None,
                 max_dense=None):
        super().__init__()
        if not 0 < p <= 1:
            raise ValueError(f"p debe estar en (0, 1]: {p!r}")
        if spectrum is None:
            spectrum = channel_null_spectrum(op, shape, channels, neighbors, boundary, max_dense=max_dense)
        if len(spectrum) != channels:
            raise ValueError(f"el espectro tiene {len(spectrum)} canales y la imagen {channels}")
        lam = torch.sort(torch.cat([l for l, _ in spectrum])).values
        n_null = len(lam)
        if n_null == 0:
            raise ValueError("el operador no tiene espacio nulo")
        target = max(1, min(n_null, round(p * n_null)))
        tau = float(lam[target - 1])
        self.ranks = [int((l <= tau * (1 + 1e-9) + 1e-12).sum()) for l, _ in spectrum]
        self.shape, self.channels = tuple(shape), channels
        self.neighbors, self.boundary = neighbors, boundary
        self.p, self.tau = float(p), tau
        self.n_null, self.rank = n_null, sum(self.ranks)
        self.p_eff = self.rank / n_null
        for c, ((_, V), r) in enumerate(zip(spectrum, self.ranks)):
            self.register_buffer(f"V{c}", V[:r].to(dtype), persistent=False)

    def _V(self, c):
        return getattr(self, f"V{c}")

    def forward(self, x):
        return torch.cat([x[:, c].reshape(x.shape[0], -1) @ self._V(c).T for c in range(self.channels)], dim=1)

    def adjoint(self, c):
        parts = torch.split(c, self.ranks, dim=1)
        return torch.stack([(part @ self._V(k)).reshape(c.shape[0], *self.shape)
                            for k, part in enumerate(parts)], dim=1)

    def pinv(self, c):
        return self.adjoint(c)

    def project(self, x):
        """S^T S x: la parte de x en los modos nulos suaves elegidos."""
        return self.adjoint(self.forward(x))

    def energy(self, c):
        """||c||^2 por muestra (B,), con c = S x."""
        return c.pow(2).sum(dim=1)

    def mse(self, x_hat, x):
        """mean((S x_hat - S x)^2) sobre lote y coeficientes: la pérdida de GSNR."""
        return self.energy(self.forward(x_hat) - self.forward(x)).mean() / self.rank


class FullNullModes(LinearOperator):
    """La S de GSNR entera (p = 1), sin matrices ni autovectores.

    Con todos los modos nulos, S es una base ortonormal de ker A, así que
    S^T S = P_N y el grafo ya no cuenta. Los coeficientes S x se dan en la base
    de píxeles (`forward` = P_N x aplanado): tienen la misma energía que en
    cualquier otra base ortonormal de ker A, de modo que la reconstrucción y la
    pérdida de GSNR son las de `ChannelNullModes(..., p=1)` (comprobado en
    `tests/test_celeba.py`), sin los 17 GB de RAM de la autodescomposición a
    128 x 128 y sin guardar nada.

    `rank` (= `n_null`, la dimensión de ker A) se calcula la primera vez que se
    pide, como la traza de P_N.
    """

    matrix_free = True

    def __init__(self, op, shape, channels, neighbors=4, boundary="open"):
        super().__init__()
        object.__setattr__(self, "_op", op)       # sin registrarlo: el modelo ya lo guarda, y S no añade nada
        self.shape, self.channels = tuple(shape), channels
        self.neighbors, self.boundary = neighbors, boundary
        self.p, self.p_eff, self._rank = 1.0, 1.0, None

    def forward(self, x):
        return self._op.null_proj(x).reshape(x.shape[0], -1)

    def adjoint(self, c):
        return self._op.null_proj(c.reshape(c.shape[0], self.channels, *self.shape))

    def pinv(self, c):
        return self.adjoint(c)

    def project(self, x):
        """S^T S x = P_N x."""
        return self._op.null_proj(x)

    def energy(self, c):
        """||c||^2 por muestra (B,), con c = S x."""
        return c.pow(2).sum(dim=1)

    @property
    @torch.no_grad()
    def rank(self):
        if self._rank is None:
            ref = next(self._op.buffers(), torch.zeros(1))
            n, trace = self.channels * self.shape[0] * self.shape[1], 0.0
            for s in range(0, n, 1024):
                k = min(1024, n - s)
                basis = torch.zeros(k, n, device=ref.device)
                basis[torch.arange(k), torch.arange(s, s + k)] = 1.0
                image = self._op.null_proj(basis.reshape(k, self.channels, *self.shape)).reshape(k, n)
                trace += float(image[torch.arange(k), torch.arange(s, s + k)].double().sum())
            self._rank = int(round(trace))
        return self._rank

    @property
    def n_null(self):
        return self.rank

    def mse(self, x_hat, x):
        """mean((S x_hat - S x)^2) sobre lote y coeficientes: la pérdida de GSNR."""
        return self.energy(self.forward(x_hat) - self.forward(x)).mean() / self.rank

"""Submuestreo en espacio k, con la misma máscara en ambas componentes o una por componente."""
import torch

from tsnr.operators.base import LinearOperator


def hermitian_flip(m):
    """m[k] -> m[-k] sobre las dos últimas dimensiones."""
    return m.flip(-2, -1).roll((1, 1), (-2, -1))


def random_mask(H, W, fraction, center=4, seed=0):
    """Máscara aleatoria uniforme con simetría hermítica.

    Muestrea por pares {k, -k}. Las frecuencias con |kx|, |ky| <= center // 2
    van siempre incluidas (bloque simétrico que contiene el DC y un centro
    `center` x `center`). Devuelve un tensor float (H, W) de 0/1 con
    aproximadamente `fraction * H * W` unos (puede sobrar uno por la paridad
    de los pares).
    """
    g = torch.Generator().manual_seed(seed)
    s = torch.rand(H, W, generator=g, dtype=torch.float64)
    s = torch.maximum(s, hermitian_flip(s))
    ky = (torch.fft.fftfreq(H) * H).round().abs()[:, None]
    kx = (torch.fft.fftfreq(W) * W).round().abs()[None, :]
    s[(ky <= center // 2) & (kx <= center // 2)] = 2.0
    n = max(1, min(H * W, round(fraction * H * W)))
    thr = s.flatten().sort(descending=True).values[n - 1]
    return (s >= thr).to(torch.float32)


def variable_density_mask(H, W, fraction, center=4, seed=0, power=2.0):
    """Máscara aleatoria de densidad variable con simetría hermítica.

    Como `random_mask`, pero la probabilidad de medir una frecuencia decae con
    su radio: peso w(k) = (1 + |k|^2)^(-power / 2), con |k| en ciclos por
    malla. Muestreo ponderado sin reemplazo (claves u^(1/w)) por pares
    {k, -k}; el centro `center` x `center` va siempre incluido.
    """
    g = torch.Generator().manual_seed(seed)
    u = torch.rand(H, W, generator=g, dtype=torch.float64)
    ky = (torch.fft.fftfreq(H) * H).round().abs()[:, None]
    kx = (torch.fft.fftfreq(W) * W).round().abs()[None, :]
    w = (1.0 + kx ** 2 + ky ** 2) ** (-power / 2)
    s = u ** (1.0 / w)
    s = torch.maximum(s, hermitian_flip(s))
    s[(ky <= center // 2) & (kx <= center // 2)] = 2.0
    n = max(1, min(H * W, round(fraction * H * W)))
    thr = s.flatten().sort(descending=True).values[n - 1]
    return (s >= thr).to(torch.float32)


class KSpaceMask(LinearOperator):
    """A x = mask * fft2(x, norm="ortho") por componente.

    `mask` es (H, W), la misma en ambas componentes (el operador conmuta con
    los proyectores de Hodge: caso compatible), o (2, H, W), una por componente
    (no conmuta). Con FFT ortonormal y máscaras hermíticas, A^T A es un
    proyector ortogonal real, así que pinv = adjoint y
    P_N x = ifft2((1 - mask) * fft2(x)).real.
    """

    def __init__(self, mask):
        super().__init__()
        mask = torch.as_tensor(mask)
        if mask.ndim not in (2, 3) or (mask.ndim == 3 and mask.shape[0] != 2):
            raise ValueError("la máscara debe tener forma (H, W) o (2, H, W)")
        mask = (mask != 0).to(torch.float32)
        if not torch.equal(mask, hermitian_flip(mask)):
            raise ValueError("la máscara no tiene simetría hermítica (mask[k] != mask[-k])")
        if not bool((mask[..., 0, 0] == 1).all()):
            raise ValueError("la máscara debe incluir el DC")
        self.register_buffer("mask", mask, persistent=False)

    @property
    def compatible(self):
        """True si las dos componentes comparten máscara."""
        return self.mask.ndim == 2 or bool(torch.equal(self.mask[0], self.mask[1]))

    def forward(self, x):
        return self.mask * torch.fft.fft2(x, norm="ortho")

    def adjoint(self, y):
        return torch.fft.ifft2(self.mask * y, norm="ortho").real

    def pinv(self, y):
        return self.adjoint(y)

    def null_proj(self, x):
        return torch.fft.ifft2((1 - self.mask) * torch.fft.fft2(x, norm="ortho"), norm="ortho").real

    def noise(self, y, generator=None):
        """Ruido blanco en las frecuencias medidas, con simetría hermítica.

        Es la transformada de un campo real blanco, vista por la máscara: así
        las medidas ruidosas siguen siendo las de un campo real (E|w_k|^2 = 1).
        """
        white = torch.randn(y.shape, device=y.device, dtype=y.real.dtype, generator=generator)
        return self.forward(white)

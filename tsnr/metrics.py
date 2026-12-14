"""Métricas de reconstrucción, por muestra.

Cocientes de normas euclídeas sobre el campo (B, 2, H, W); en todas, menos es mejor:

    nrmse        |x_hat - x| / |x|                    error total
    rmse         sqrt(mean((x_hat - x)^2))            error total, sin normalizar
    nrmse_null   |P_N (x_hat - x)| / |P_N x|          error solo en el espacio nulo
    nrmse_range  |P_R (x_hat - x)| / |P_R x|          error en el rango (P_R = A^+ A);
                                                      es 0 sin ruido en las medidas
    err_g, err_c, err_h   |Pi_j (x_hat - x)| / |x|    error por componente de Hodge;
                                                      err_g^2 + err_c^2 + err_h^2 = nrmse^2
    null_g, null_c, null_h   |P_N Pi_j (x_hat - x)| / |x|   lo mismo dentro del espacio nulo: los
                                                      términos N_g, N_c, N_h de la pérdida
    grad_ratio   |Pi_g x_hat| / |x_hat|               parte gradiente de la reconstrucción
    div          |d0T x_hat| / |x_hat|                divergencia de la reconstrucción
    div_err      |d0T (x_hat - x)| / |x|              error en la divergencia
    residual     |A x_hat - y| / |y|                  consistencia con las medidas

Los errores por componente se normalizan con |x| y no con |Pi_j x| porque hay
componentes nulas en los datos (la gradiente en el conjunto solenoidal, la
armónica en todos).

Y las dos métricas habituales de imagen, con las dos componentes del campo
como canales; en estas, más es mejor:

    psnr         10 log10(R^2 / MSE), en dB           MSE sobre las 2 H W entradas
    ssim         SSIM de Wang et al. (2004)           media sobre componentes y ventanas

Un campo no tiene un máximo fijo como una imagen en [0, 1], así que el rango
R es el del campo verdadero de cada muestra: max - min sobre sus dos
componentes. El SSIM usa la ventana gaussiana estándar (11 x 11, sigma 1.5,
K1 = 0.01, K2 = 0.03, solo ventanas completas), con ese mismo R.

Para una imagen (k = 0, `image_metrics`) son las mismas, con los modos (c, h) de
`ScalarHodge` en vez de (g, c, h), sin las de divergencia, con el error en el
rango y en el espacio nulo también sin normalizar (`rmse_range`, `rmse_null`:
rmse^2 = rmse_range^2 + rmse_null^2) y con el rango fijo R = 1 de una imagen
en [0, 1] para el PSNR y el SSIM. `signal_metrics` elige según el grado de la
descomposición de Hodge.
"""
import torch
import torch.nn.functional as F

from tsnr.complex.grid import d0T

EPS = 1e-12
NAMES = ("nrmse", "rmse", "nrmse_null", "nrmse_range", "err_g", "err_c", "err_h", "null_g", "null_c", "null_h",
         "grad_ratio", "div", "div_err", "residual", "psnr", "ssim")
IMAGE_NAMES = ("nrmse", "rmse", "nrmse_null", "nrmse_range", "rmse_null", "rmse_range", "err_c", "err_h",
               "null_c", "null_h", "residual", "psnr", "ssim")
IMAGE_RANGE = 1.0         # imágenes en [0, 1]
SSIM_WINDOW, SSIM_SIGMA, SSIM_K = 11, 1.5, (0.01, 0.03)


def norm(u):
    """Norma euclídea por muestra (B,), sobre todas las demás dimensiones."""
    return torch.linalg.vector_norm(u.reshape(u.shape[0], -1), dim=1)


def _ratio(num, den):
    return num / den.clamp_min(EPS)


def data_range(x):
    """Rango del campo verdadero por muestra (B,): max - min sobre las dos componentes."""
    flat = x.reshape(x.shape[0], -1)
    return (flat.max(1).values - flat.min(1).values).clamp_min(EPS)


def rmse(e):
    """Raíz del error cuadrático medio por muestra (B,), sobre todas las entradas."""
    return e.reshape(e.shape[0], -1).pow(2).mean(1).sqrt()


def psnr(x_hat, x, R=None):
    """PSNR por muestra (B,), en dB: 10 log10(R^2 / MSE) con R = `data_range(x)`
    (o el rango fijo `R`, 1 para una imagen en [0, 1]).

    Con una reconstrucción exacta el MSE se acota por abajo y el valor satura (no es infinito).
    """
    mse = (x_hat - x).reshape(x.shape[0], -1).pow(2).mean(1)
    R = data_range(x) if R is None else torch.as_tensor(float(R), dtype=x.dtype, device=x.device)
    return 10 * torch.log10(R ** 2 / mse.clamp_min(EPS ** 2))


def _gaussian(size, sigma, like):
    g = torch.arange(size, dtype=like.dtype, device=like.device) - (size - 1) / 2
    g = torch.exp(-g ** 2 / (2 * sigma ** 2))
    return g / g.sum()


def ssim(x_hat, x, window=SSIM_WINDOW, sigma=SSIM_SIGMA, R=None):
    """SSIM por muestra (B,): media sobre las componentes y sobre las ventanas completas.

    Ventana gaussiana de `window` x `window` (recortada al lado del campo si no cabe).
    `R`: rango fijo (1 para una imagen en [0, 1]); por defecto, el de cada muestra.
    """
    B, C, H, W = x.shape
    gh, gw = _gaussian(min(window, H), sigma, x), _gaussian(min(window, W), sigma, x)
    kernel = (gh[:, None] * gw[None, :]).expand(C, 1, -1, -1)
    mean = lambda u: F.conv2d(u, kernel, groups=C)
    R = data_range(x)[:, None, None, None] if R is None else float(R)
    c1, c2 = (SSIM_K[0] * R) ** 2, (SSIM_K[1] * R) ** 2
    ma, mb = mean(x_hat), mean(x)
    va, vb, cov = mean(x_hat * x_hat) - ma * ma, mean(x * x) - mb * mb, mean(x_hat * x) - ma * mb
    s = (2 * ma * mb + c1) * (2 * cov + c2) / ((ma * ma + mb * mb + c1) * (va + vb + c2))
    return s.reshape(B, -1).mean(1)


@torch.no_grad()
def field_metrics(op, hodge, x_hat, x, y):
    """-> dict {nombre: tensor (B,)} con las métricas de `NAMES`."""
    e = x_hat - x
    e_null, x_null = op.null_proj(e), op.null_proj(x)
    nx, parts = norm(x), hodge.split(e)
    return {
        "nrmse": _ratio(norm(e), nx),
        "rmse": rmse(e),
        "nrmse_null": _ratio(norm(e_null), norm(x_null)),
        "nrmse_range": _ratio(norm(e - e_null), norm(x - x_null)),
        "err_g": _ratio(norm(parts["g"]), nx),
        "err_c": _ratio(norm(parts["c"]), nx),
        "err_h": _ratio(norm(parts["h"]), nx),
        **{f"null_{j}": _ratio(norm(op.null_proj(parts[j])), nx) for j in ("g", "c", "h")},
        "grad_ratio": _ratio(norm(hodge.project("g", x_hat)), norm(x_hat)),
        "div": _ratio(norm(d0T(x_hat)), norm(x_hat)),
        "div_err": _ratio(norm(d0T(e)), nx),
        "residual": _ratio(norm(op(x_hat) - y), norm(y)),
        "psnr": psnr(x_hat, x),
        "ssim": ssim(x_hat, x),
    }


@torch.no_grad()
def image_metrics(op, hodge, x_hat, x, y, R=IMAGE_RANGE):
    """-> dict {nombre: tensor (B,)} con las métricas de `IMAGE_NAMES` (imagen, k = 0)."""
    e = x_hat - x
    e_null, x_null = op.null_proj(e), op.null_proj(x)
    nx, parts = norm(x), hodge.split(e)
    return {
        "nrmse": _ratio(norm(e), nx),
        "rmse": rmse(e),
        "nrmse_null": _ratio(norm(e_null), norm(x_null)),
        "nrmse_range": _ratio(norm(e - e_null), norm(x - x_null)),
        "rmse_null": rmse(e_null),
        "rmse_range": rmse(e - e_null),
        **{f"err_{j}": _ratio(norm(parts[j]), nx) for j in hodge.modes},
        **{f"null_{j}": _ratio(norm(op.null_proj(parts[j])), nx) for j in hodge.modes},
        "residual": _ratio(norm(op(x_hat) - y), norm(y)),
        "psnr": psnr(x_hat, x, R),
        "ssim": ssim(x_hat, x, R=R),
    }


def signal_metrics(op, hodge, x_hat, x, y):
    """Métricas de un campo (k = 1, `field_metrics`) o de una imagen (k = 0, `image_metrics`)."""
    return (image_metrics if getattr(hodge, "degree", 1) == 0 else field_metrics)(op, hodge, x_hat, x, y)


def metric_names(hodge):
    return IMAGE_NAMES if getattr(hodge, "degree", 1) == 0 else NAMES


class MetricMeter:
    """Acumula métricas por muestra y devuelve su media."""

    def __init__(self):
        self.sums, self.count = {}, 0

    def update(self, values):
        for k, v in values.items():
            self.sums[k] = self.sums.get(k, 0.0) + v.double().sum()
        self.count += len(next(iter(values.values())))

    def mean(self):
        return {k: float(v) / self.count for k, v in self.sums.items()}


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())

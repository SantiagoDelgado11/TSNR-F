"""Score por componente de Hodge (esqueleto; docs/TSNR_como_subir_rendimiento.md, §6).

En vez de una regresión determinista, un prior de difusión cuya red predice el
ruido separado por componentes:

    eps_theta(x_t, t) = sum_j Pi_j eps^j_theta(x_t, t)

con una cabeza por modo de Hodge sobre el mismo tronco (la `UNetLeon` del
resto del repo). Como sum_j Pi_j = I la suma puede representar cualquier
ruido: lo que la separación permite es un nivel de ruido y un peso de pérdida
distintos por componente (`ddnm.hodge_noise`, `ddnm.diffusion_loss`) y, al
muestrear, una incertidumbre por componente.

ESTO ES SOLO LA ESTRUCTURA. No hay script de entrenamiento ni pesos: falta
decidir el calendario de ruido, el condicionamiento en t (aquí, el más simple
posible: un canal constante con t / T) y el presupuesto. `ddnm.ddnm_sample`
funciona con cualquier red, entrenada o no, y garantiza A x_hat = y.
"""
import torch
from torch import nn

from tsnr.models.unet import UNetLeon


class ComponentScore(nn.Module):
    """eps_theta(x_t, t) = sum_j Pi_j eps^j_theta(x_t, t).

    hodge    : descomposición de Hodge (`TorusHodge` o `ScalarHodge`); da los modos.
    channels : canales de la señal (2 para un campo, 3 para una imagen RGB).
    modes    : cabezas activas (por defecto, todos los modos de `hodge`).

    La red recibe x_t y un canal constante con el tiempo normalizado t / T.
    """

    def __init__(self, hodge, channels, base_channel=64, padding_mode="zeros", modes=None):
        super().__init__()
        known = tuple(hodge.modes)
        modes = known if modes is None else tuple(modes)
        if not modes or any(j not in known for j in modes) or len(set(modes)) != len(modes):
            raise ValueError(f"modes debe ser un subconjunto no vacío de {known}: {modes!r}")
        self.hodge, self.channels, self.modes = hodge, int(channels), modes
        self.unet = UNetLeon(self.channels + 1, base_channel, padding_mode,
                             out_channels=self.channels * len(modes))

    def heads(self, x_t, t):
        """-> {modo: eps^j (B, C, H, W)}, antes de proyectar. `t` en [0, 1]: escalar o tensor (B,)."""
        t = torch.as_tensor(t, dtype=x_t.dtype, device=x_t.device).reshape(-1, 1, 1, 1)
        clock = t.expand(x_t.shape[0], 1, *x_t.shape[2:])
        out, c = self.unet(torch.cat([x_t, clock], dim=1)), self.channels
        return {j: out[:, c * i:c * i + c] for i, j in enumerate(self.modes)}

    def components(self, x_t, t):
        """-> {modo: Pi_j eps^j}: la predicción de cada componente, ya proyectada."""
        return {j: self.hodge.project(j, v) for j, v in self.heads(x_t, t).items()}

    def forward(self, x_t, t):
        return sum(self.components(x_t, t).values())

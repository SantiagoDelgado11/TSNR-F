"""Denoiser del plug-and-play de GSNR: DnCNN con promedio sobre giros y reflejos.

GSNR (`pnp_gnpn_deblur.py`) usa por defecto el DnCNN de deepinv con los pesos
«lipschitz» (entrenado para ruido de desviación 2/255, con la constante de
Lipschitz acotada para que el plug-and-play converja; Pesquet et al., 2021),
envuelto en un denoiser equivariante (Terris et al., 2024). Aquí está la misma
red sin depender de deepinv: 20 convoluciones 3x3 de 64 canales con ReLU, sin
normalización, y salida residual. Los nombres de los parámetros son los de
deepinv, así que sus pesos se cargan tal cual.

Los pesos se descargan la primera vez del repositorio público de deepinv en
Hugging Face y quedan en la caché de `torch.hub`; con `path` se leen de un
archivo local (para un equipo sin conexión).

`D4Average` es el denoiser equivariante: la media de T_g^{-1} D(T_g x) sobre
los cuatro giros de 90 grados y el reflejo horizontal (8 evaluaciones). GSNR
recorre el mismo grupo con 16 evaluaciones que no pesan igual a todos sus
elementos (pide 4 reflejos de un eje, que solo tiene 2); aquí la media es la
uniforme, que es la definición.
"""
import torch
from torch import nn

WEIGHTS_URL = "https://huggingface.co/deepinv/dncnn/resolve/main/{name}?download=true"
WEIGHTS = {"lipschitz": "dncnn_sigma2_lipschitz_color.pth",      # el de GSNR (`download_lipschitz`)
           "plain": "dncnn_sigma2_color.pth"}


class DnCNN(nn.Module):
    """x -> x + f(x), con f de `depth` convoluciones 3x3 (`width` canales) y ReLU entre ellas."""

    def __init__(self, channels=3, depth=20, width=64):
        super().__init__()
        self.in_conv = nn.Conv2d(channels, width, 3, padding=1)
        self.conv_list = nn.ModuleList(nn.Conv2d(width, width, 3, padding=1) for _ in range(depth - 2))
        self.out_conv = nn.Conv2d(width, channels, 3, padding=1)

    def forward(self, x):
        h = torch.relu(self.in_conv(x))
        for conv in self.conv_list:
            h = torch.relu(conv(h))
        return self.out_conv(h) + x


class D4Average(nn.Module):
    """Denoiser equivariante: media de T_g^{-1} D(T_g x) sobre giros de 90 grados y reflejo."""

    def __init__(self, denoiser):
        super().__init__()
        self.denoiser = denoiser

    def forward(self, x):
        out = torch.zeros_like(x)
        for flip in (False, True):
            v = x.flip(-1) if flip else x
            for k in range(4):
                d = torch.rot90(self.denoiser(torch.rot90(v, k, (-2, -1))), -k, (-2, -1))
                out += d.flip(-1) if flip else d
        return out / 8


def load_dncnn(weights="lipschitz", path=None):
    """DnCNN en color con pesos preentrenados, en modo evaluación y sin gradientes.

    weights : "lipschitz" (el de GSNR) o "plain", los dos de deepinv.
    path    : archivo local con los pesos, en vez de descargarlos.
    """
    if path is not None:
        state = torch.load(path, map_location="cpu", weights_only=True)
    else:
        if weights not in WEIGHTS:
            raise ValueError(f"pesos desconocidos: {weights!r} (opciones: {tuple(WEIGHTS)})")
        name = WEIGHTS[weights]
        state = torch.hub.load_state_dict_from_url(WEIGHTS_URL.format(name=name), map_location="cpu",
                                                   file_name=name, weights_only=True)
    model = DnCNN()
    model.load_state_dict(state)
    return model.eval().requires_grad_(False)


def build_denoiser(weights="lipschitz", equivariant=True, path=None, device=None):
    """El denoiser de GSNR: DnCNN y, con `equivariant`, su media sobre giros y reflejos."""
    model = load_dncnn(weights, path)
    return (D4Average(model) if equivariant else model).to(device)

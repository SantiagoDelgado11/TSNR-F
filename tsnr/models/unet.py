"""U-Net predictora de GSNR (`UNetLeon`).

Portada de `other_models.py` de https://github.com/yromariogh/GSNR, que a su vez
la adapta de https://github.com/usuyama/pytorch-unet. Es la red del artículo:
codificador de cuatro niveles con bloques de doble convolución 3x3 + ReLU de C,
2C, 4C y 8C canales (C = 64) y max-pooling 2x2; decodificador con
sobremuestreo al vecino más cercano y conexiones de salto, y una convolución
1x1 final. La arquitectura y los nombres de las capas son los mismos: los pesos
de GSNR se cargan sin cambios. `padding_mode` elige el relleno:

  "zeros" (por defecto): la red original de GSNR.
  "circular": las convoluciones envuelven el borde, coherente con un campo
             definido en el toro. Lo hace `PeriodicConv2d`, que rellena con dos
             concatenaciones: da exactamente lo mismo que
             `nn.Conv2d(padding_mode="circular")` y es ~1.5x más rápido.

`out_channels` cambia solo la última convolución 1x1 (por defecto, tantos
canales como la entrada, igual que GSNR). Los modelos de `heads.py` la usan
como cabezas: una convolución 1x1 con 2k canales de salida son k cabezas de 2
canales sobre el mismo tronco.

El lado de la entrada debe ser múltiplo de 8 (tres reducciones a la mitad).
"""
import torch
import torch.nn.functional as F
from torch import nn


class PeriodicConv2d(nn.Conv2d):
    """Convolución 3x3 con relleno periódico de 1 píxel.

    Mismos parámetros (`weight`, `bias`) y misma salida que
    `nn.Conv2d(..., 3, padding=1, padding_mode="circular")`.
    """

    def __init__(self, in_channels, out_channels):
        super().__init__(in_channels, out_channels, 3, padding=0)

    def forward(self, x):
        x = torch.cat([x[..., -1:, :], x, x[..., :1, :]], dim=-2)
        x = torch.cat([x[..., -1:], x, x[..., :1]], dim=-1)
        return F.conv2d(x, self.weight, self.bias)


def conv3x3(in_channels, out_channels, padding_mode="zeros"):
    if padding_mode == "circular":
        return PeriodicConv2d(in_channels, out_channels)
    return nn.Conv2d(in_channels, out_channels, 3, padding=1, padding_mode=padding_mode)


def double_conv(in_channels, out_channels, padding_mode="zeros"):
    return nn.Sequential(
        conv3x3(in_channels, out_channels, padding_mode),
        nn.ReLU(inplace=True),
        conv3x3(out_channels, out_channels, padding_mode),
        nn.ReLU(inplace=True),
    )


class UNetLeon(nn.Module):
    def __init__(self, n_channels=2, base_channel=64, padding_mode="zeros", out_channels=None):
        super().__init__()
        c, pm = base_channel, padding_mode
        self.dconv_down1 = double_conv(n_channels, c, pm)
        self.dconv_down2 = double_conv(c, c * 2, pm)
        self.dconv_down3 = double_conv(c * 2, c * 4, pm)
        self.dconv_down4 = double_conv(c * 4, c * 8, pm)

        self.maxpool = nn.MaxPool2d(2)
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")

        self.dconv_up3 = double_conv(c * 12, c * 4, pm)
        self.dconv_up2 = double_conv(c * 6, c * 2, pm)
        self.dconv_up1 = double_conv(c * 3, c, pm)

        self.conv_last = nn.Conv2d(c, out_channels or n_channels, 1)

    def forward(self, x):
        if x.shape[-2] % 8 or x.shape[-1] % 8:
            raise ValueError(f"el tamaño {tuple(x.shape[-2:])} no es múltiplo de 8")
        conv1 = self.dconv_down1(x)
        conv2 = self.dconv_down2(self.maxpool(conv1))
        conv3 = self.dconv_down3(self.maxpool(conv2))
        x = self.dconv_down4(self.maxpool(conv3))

        x = self.dconv_up3(torch.cat([self.upsample(x), conv3], dim=1))
        x = self.dconv_up2(torch.cat([self.upsample(x), conv2], dim=1))
        x = self.dconv_up1(torch.cat([self.upsample(x), conv1], dim=1))
        return self.conv_last(x)

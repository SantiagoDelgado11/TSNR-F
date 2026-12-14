"""CIFAR-10 como fuente de campos vectoriales en el toro 32 x 32.

Lee el formato oficial "python version" (lotes pickle) sin torchvision y
trabaja a la resolución nativa, sin ampliar. Cada campo sale de dos
potenciales tomados de las imágenes, con los operadores discretos del complejo:

    u = rot(psi) + grad(phi) = d1T(psi) + d0(phi)

    psi (en caras)    = luminancia de la imagen
    phi (en vértices) = un canal de croma (Cb o Cr)

Cada potencial se estandariza (media 0, desviación 1) y se multiplica por una
ventana que lo lleva a cero en un margen de pocos píxeles: sin ella, el corte de
la imagen al envolverla en el toro crea un salto en el borde. La ventana se
aplica a los potenciales, nunca a la velocidad, para que `rot(psi)` siga siendo
exactamente solenoidal y `grad(phi)` exactamente irrotacional. El campo no
tiene parte armónica: su media espacial es cero por construcción.

Tres conjuntos (`kind`):

    "sol"      (a) solenoidal:         psi = luminancia, phi = 0
    "coupled"  (b) mixto acoplado:     phi = croma de la misma imagen
    "indep"    (c) mixto independiente: phi = croma de otra imagen al azar

En los mixtos, cada parte se normaliza por separado: la gradiente lleva la
fracción `grad_fraction` de la energía y la rotacional el resto, y el campo
tiene RMS 1. (b) y (c) tienen las mismas distribuciones marginales de psi y de
phi; solo cambia si van acopladas.

Particiones (`split`): "train" (45 000), "val" (5 000, apartadas del
entrenamiento oficial con semilla fija) y "test" (10 000, el test oficial).
"""
import hashlib
import pickle
import tarfile
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import torch

from tsnr.complex.grid import d0, d1T

URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
MD5 = "c58f30108f718f92721af3b95e74349a"
FOLDER = "cifar-10-batches-py"
DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "datasets"

SIZE = 32
KINDS = ("sol", "coupled", "indep")
SPLITS = ("train", "val", "test")
N_VAL = 5000
SPLIT_SEED = 0      # semilla de la partición entrenamiento / validación
PARTNER_SEED = 1    # semilla de la imagen pareja de (c)
EPS = 1e-6


def _md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def has_cifar10(root=DEFAULT_ROOT):
    """True si CIFAR-10 está extraído o al menos descargado en `root`."""
    root = Path(root)
    return (root / FOLDER / "test_batch").exists() or (root / "cifar-10-python.tar.gz").exists()


def ensure_cifar10(root=DEFAULT_ROOT, download=True):
    """Devuelve la carpeta extraída; extrae el .tar.gz o lo descarga si falta."""
    root = Path(root)
    folder = root / FOLDER
    if (folder / "test_batch").exists():
        return folder
    tar = root / "cifar-10-python.tar.gz"
    if not tar.exists():
        if not download:
            raise FileNotFoundError(f"no está {tar}; usa download=True")
        root.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, tar)
    if _md5(tar) != MD5:
        raise RuntimeError(f"{tar} está corrupto (md5 no coincide)")
    with tarfile.open(tar) as t:
        if hasattr(tarfile, "data_filter"):
            t.extractall(root, filter="data")
        else:
            t.extractall(root)
    return folder


def _load_official(split, root, download):
    folder = ensure_cifar10(root, download)
    files = [f"data_batch_{k}" for k in range(1, 6)] if split == "train" else ["test_batch"]
    xs, ys = [], []
    for name in files:
        with open(folder / name, "rb") as f, warnings.catch_warnings():
            warnings.simplefilter("ignore")  # dtype antiguo en los pickles (numpy >= 2.4)
            d = pickle.load(f, encoding="bytes")
        xs.append(d[b"data"])
        ys.extend(d[b"labels"])
    x = np.concatenate(xs).reshape(-1, 3, SIZE, SIZE)
    return torch.from_numpy(x), torch.tensor(ys, dtype=torch.int64)


def split_indices(split):
    """Índices (ordenados) de `split` dentro del conjunto oficial del que sale.

    "train" y "val" parten las 50 000 imágenes oficiales de entrenamiento con
    una permutación de semilla fija; "test" son las 10 000 oficiales de test.
    """
    if split == "test":
        return torch.arange(10000)
    if split not in ("train", "val"):
        raise ValueError(f"split desconocido: {split!r}")
    perm = torch.randperm(50000, generator=torch.Generator().manual_seed(SPLIT_SEED))
    part = perm[:N_VAL] if split == "val" else perm[N_VAL:]
    return part.sort().values


def load_cifar10(split="train", root=DEFAULT_ROOT, download=True):
    """-> (imágenes uint8 (N, 3, 32, 32), etiquetas int64 (N,)) de la partición."""
    x, y = _load_official("test" if split == "test" else "train", root, download)
    idx = split_indices(split)
    return x[idx], y[idx]


def edge_window(n, margin, dtype=torch.float32):
    """Ventana de longitud n: 1 en el interior y rampa de coseno de `margin` píxeles
    hacia 0 en cada extremo (margin = 0 la desactiva)."""
    w = torch.ones(n, dtype=torch.float64)
    if margin > 0:
        if 2 * margin > n:
            raise ValueError(f"el margen {margin} no cabe en {n} píxeles")
        ramp = 0.5 * (1 - torch.cos(torch.pi * (torch.arange(margin, dtype=torch.float64) + 0.5) / margin))
        w[:margin] = ramp
        w[n - margin:] = ramp.flip(0)
    return w.to(dtype)


def luminance(x):
    """(B, 3, H, W) en [0, 1] -> luminancia Y (B, H, W)."""
    return 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]


def chroma_channel(x, chroma="cb"):
    """(B, 3, H, W) en [0, 1] -> croma Cb o Cr (B, H, W) (BT.601)."""
    if chroma == "cb":
        return 0.564 * (x[:, 2] - luminance(x))
    if chroma == "cr":
        return 0.713 * (x[:, 0] - luminance(x))
    raise ValueError(f"croma desconocido: {chroma!r}")


def to_potential(channel, margin=3):
    """Canal (B, H, W) -> potencial estandarizado y con ventana.

    Un canal constante (por ejemplo, la croma de una imagen gris) da potencial 0.
    """
    p = channel - channel.mean(dim=(-2, -1), keepdim=True)
    std = p.std(dim=(-2, -1), keepdim=True)
    p = torch.where(std > EPS, p / std.clamp_min(EPS), torch.zeros_like(p))
    wy = edge_window(p.shape[-2], margin, p.dtype).to(p.device)
    wx = edge_window(p.shape[-1], margin, p.dtype).to(p.device)
    return p * (wy[:, None] * wx[None, :])


def _unit_rms(u):
    rms = u.pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt()
    return torch.where(rms > EPS, u / rms.clamp_min(EPS), torch.zeros_like(u))


def potentials_to_field(psi, phi=None, grad_fraction=0.5):
    """u = rot(psi) + grad(phi), cada parte normalizada por separado.

    Sin `phi`, el campo es solenoidal con RMS 1. Con `phi`, la parte gradiente
    lleva la fracción `grad_fraction` de la energía y el campo tiene RMS 1
    (salvo que uno de los potenciales sea nulo).
    """
    rot = _unit_rms(d1T(psi))
    if phi is None:
        return rot
    grad = _unit_rms(d0(phi))
    return (1 - grad_fraction) ** 0.5 * rot + grad_fraction ** 0.5 * grad


class CIFARFields:
    """Campos (2, 32, 32) a partir de CIFAR-10; ver el docstring del módulo.

    split         : "train", "val" o "test".
    kind          : "sol", "coupled" o "indep".
    margin        : píxeles de la rampa de la ventana de los potenciales.
    chroma        : canal de croma para phi, "cb" o "cr".
    grad_fraction : fracción de energía de la parte gradiente en los mixtos.
    dtype         : tipo de los campos (float64 para tests).

    En "indep", la imagen pareja de cada índice es fija (semilla constante) y
    pertenece a la misma partición, así que el conjunto no cambia entre corridas.
    """

    def __init__(self, split="train", kind="sol", margin=3, chroma="cb", grad_fraction=0.5,
                 root=DEFAULT_ROOT, download=True, dtype=torch.float32):
        if split not in SPLITS:
            raise ValueError(f"split desconocido: {split!r}")
        if kind not in KINDS:
            raise ValueError(f"kind desconocido: {kind!r}")
        if not 0 < grad_fraction < 1:
            raise ValueError(f"grad_fraction debe estar en (0, 1): {grad_fraction!r}")
        self.images, self.labels = load_cifar10(split, root, download)
        self.split, self.kind = split, kind
        self.margin, self.chroma, self.grad_fraction = margin, chroma, grad_fraction
        self.dtype = dtype
        n = len(self.images)
        # Pareja de (c): el siguiente en un orden aleatorio cíclico, así nunca
        # coincide con la propia imagen.
        order = torch.randperm(n, generator=torch.Generator().manual_seed(PARTNER_SEED + SPLITS.index(split)))
        self.partner = torch.empty(n, dtype=torch.int64)
        self.partner[order] = order.roll(-1)

    def __len__(self):
        return len(self.images)

    def potentials(self, idx, device=None):
        """-> (psi, phi) de los índices `idx`; phi es None en "sol"."""
        idx = torch.as_tensor(idx).flatten().cpu()
        x = self.images[idx].to(device=device, dtype=self.dtype) / 255.0
        psi = to_potential(luminance(x), self.margin)
        if self.kind == "sol":
            return psi, None
        if self.kind == "indep":
            x = self.images[self.partner[idx]].to(device=device, dtype=self.dtype) / 255.0
        return psi, to_potential(chroma_channel(x, self.chroma), self.margin)

    def batch(self, idx, device=None):
        """Campos (B, 2, 32, 32) de los índices `idx`, calculados en `device`."""
        psi, phi = self.potentials(idx, device)
        return potentials_to_field(psi, phi, self.grad_fraction)

    def __getitem__(self, idx):
        return self.batch([int(idx)])[0]

    def tensor(self, device=None, chunk=5000):
        """Todos los campos de la partición, (N, 2, 32, 32), en `device`."""
        idx = torch.arange(len(self))
        return torch.cat([self.batch(idx[s:s + chunk], device) for s in range(0, len(self), chunk)])


if __name__ == "__main__":
    folder = ensure_cifar10()
    print(f"CIFAR-10 listo en {folder}")

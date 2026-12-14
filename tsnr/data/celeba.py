"""CelebA como imágenes RGB (0-cocadenas), con la preparación de GSNR.

GSNR (`load_data.py`, `predict_sx.py`) lee los JPEG alineados de 178 x 218,
los pasa a [0, 1] y los redimensiona directamente a n x n, sin recortar (la
cara queda algo achatada), y entrena con las 10 000 primeras imágenes. Aquí es
lo mismo, con las particiones oficiales de CelebA:

    train  162 770 imágenes (000001-162770); se cargan las `n` primeras
    val     19 867 imágenes (162771-182637)
    test    19 962 imágenes (182638-202599)

`resize`: "stretch" (el de GSNR) o "center_crop" (recorte centrado al lado
corto y luego redimensionado, sin deformar).

Dónde se buscan los datos, dentro de `root` (por defecto `datasets/celeba`):

    1. La distribución oficial, tal como la deja torchvision o Kaggle:
           <root>/img_align_celeba/*.jpg   (o <root>/celeba/img_align_celeba/)
           <root>/list_eval_partition.txt  (o .csv; opcional: sin él se usan
                                            los rangos oficiales de arriba)
    2. Una carpeta por partición, como en GSNR:
           <root>/train/*.jpg   <root>/val/*.jpg   <root>/test/*.jpg

Si no hay nada, se intenta `torchvision.datasets.CelebA(download=True)`, que
baja los archivos de Google Drive (necesita el paquete `gdown`). Esa descarga
falla a menudo por la cuota diaria de Drive: el error explica entonces cómo
poner los datos a mano.

Las imágenes ya redimensionadas se guardan en `<root>/cache_tsnr/` como uint8
(10 000 imágenes a 128 x 128 son 470 MB): la primera lectura tarda alrededor de
un minuto y las siguientes son inmediatas. Se devuelven como uint8
(N, 3, n, n); `to_float` las lleva a [0, 1].

Uso:
    python -m tsnr.data.celeba --root D:/datos/celeba --size 64 128
"""
import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "datasets" / "celeba"
SPLITS = ("train", "val", "test")
OFFICIAL = {"train": (0, 162770), "val": (162770, 182637), "test": (182637, 202599)}
N_OFFICIAL = 202599
RESIZE = ("stretch", "center_crop")
EXTENSIONS = (".jpg", ".jpeg", ".png")
IMAGE_DIRS = ("img_align_celeba", "celeba/img_align_celeba", "img_align_celeba/img_align_celeba")
PARTITION_FILES = ("list_eval_partition.txt", "celeba/list_eval_partition.txt", "list_eval_partition.csv")
SPLIT_FOLDERS = {"train": ("train",), "val": ("val", "valid", "validation"), "test": ("test",)}
CACHE = "cache_tsnr"
DRIVE_URL = "https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html"


def to_float(x):
    """uint8 (N, 3, n, n) -> float32 en [0, 1]; lo que ya es flotante se deja igual."""
    return x.float().div(255) if x.dtype == torch.uint8 else x


def missing_message(root, cause=None):
    """Qué falta y cómo poner CelebA a mano en `root`."""
    root = Path(root)
    lines = [f"no se encuentra CelebA en {root}."]
    if cause is not None:
        lines.append(f"La descarga automática con torchvision falló: {type(cause).__name__}: {cause}")
        lines.append("(Google Drive corta las descargas de CelebA al superar su cuota diaria, y torchvision "
                     "necesita el paquete `gdown`.)")
    lines += [
        "Para poner los datos a mano:",
        "  1. Descarga `img_align_celeba.zip` (1,4 GB) y `list_eval_partition.txt` de la página oficial,",
        f"     {DRIVE_URL} (carpetas Img y Eval de su Google Drive), o del espejo «CelebFaces Attributes",
        "     (CelebA) Dataset» de Kaggle (que trae `list_eval_partition.csv`).",
        f"  2. Descomprime el zip de forma que queden {(root / 'img_align_celeba').as_posix()}/000001.jpg ... 202599.jpg",
        f"     y copia el archivo de particiones a {root}.",
        "  3. O bien, si ya tienes las imágenes repartidas: una carpeta por partición,",
        f"     {root / 'train'}, {root / 'val'} y {root / 'test'}.",
        "Otra carpeta: `data.root=<ruta>` en la configuración (o `--root` en `python -m tsnr.data.celeba`).",
    ]
    return "\n".join(lines)


def _images(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in EXTENSIONS)


def find_layout(root):
    """-> ("aligned", carpeta de imágenes, archivo de particiones o None),
    ("folders", {split: carpeta}) o None si en `root` no hay nada reconocible."""
    root = Path(root)
    for rel in IMAGE_DIRS:
        folder = root / rel
        if folder.is_dir() and any(p.suffix.lower() in EXTENSIONS for p in folder.iterdir()):
            partition = next((root / f for f in PARTITION_FILES if (root / f).is_file()), None)
            return "aligned", folder, partition
    folders = {}
    for split, names in SPLIT_FOLDERS.items():
        folders[split] = next((root / n for n in names if (root / n).is_dir()), None)
    if folders["train"] is not None:
        return "folders", folders
    return None


def _read_partition(path):
    """-> {nombre de archivo: 0 | 1 | 2} de `list_eval_partition` (.txt con espacios o .csv con comas)."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.replace(",", " ").split()
            if len(parts) == 2 and parts[1] in ("0", "1", "2"):
                out[parts[0]] = int(parts[1])
    if not out:
        raise ValueError(f"{path} no tiene líneas «nombre partición» con particiones 0, 1 o 2")
    return out


def split_files(root, split):
    """Archivos de la partición `split`, ordenados por nombre (el orden oficial)."""
    if split not in SPLITS:
        raise ValueError(f"split desconocido: {split!r} (opciones: {SPLITS})")
    layout = find_layout(root)
    if layout is None:
        raise FileNotFoundError(missing_message(root))
    if layout[0] == "folders":
        folder = layout[1][split]
        if folder is None:
            raise FileNotFoundError(f"en {root} hay una carpeta por partición pero falta la de {split!r} "
                                    f"(se busca {' o '.join(SPLIT_FOLDERS[split])})")
        return _images(folder)
    _, folder, partition = layout
    files = _images(folder)
    if partition is not None:
        codes = _read_partition(partition)
        return [p for p in files if codes.get(p.name) == SPLITS.index(split)]
    if len(files) != N_OFFICIAL:
        raise FileNotFoundError(
            f"en {folder} hay {len(files)} imágenes y falta `list_eval_partition.txt`: sin él las particiones "
            f"oficiales solo se pueden deducir del orden si están las {N_OFFICIAL}. Copia ese archivo a {root}.")
    a, b = OFFICIAL[split]
    return files[a:b]


def _torchvision_download(root):
    from torchvision.datasets import CelebA
    CelebA(root=str(root), split="all", target_type="attr", download=True)


def ensure_celeba(root=DEFAULT_ROOT, download=True):
    """Comprueba que CelebA está en `root`; si no, intenta bajarlo con torchvision."""
    root = Path(root)
    if find_layout(root) is not None:
        return root
    if not download:
        raise FileNotFoundError(missing_message(root))
    root.mkdir(parents=True, exist_ok=True)
    try:
        _torchvision_download(root)
    except Exception as error:                      # cuota de Drive, falta gdown, sin red, md5 incorrecto...
        raise FileNotFoundError(missing_message(root, error)) from error
    if find_layout(root) is None:
        raise FileNotFoundError(missing_message(root))
    return root


def _load_one(path, size, resize):
    from PIL import Image
    with Image.open(path) as image:
        image = image.convert("RGB")
        if resize == "center_crop":
            w, h = image.size
            side = min(w, h)
            left, top = (w - side) // 2, (h - side) // 2
            image = image.crop((left, top, left + side, top + side))
        image = image.resize((size, size), Image.BILINEAR)       # con suavizado al reducir, como antialias=True
        return np.asarray(image, dtype=np.uint8).transpose(2, 0, 1)


def _cache_path(root, split, size, resize, files):
    key = hashlib.sha1("\n".join(p.name for p in files).encode()).hexdigest()[:10]
    return Path(root) / CACHE / f"{split}_{size}_{resize}_{len(files)}_{key}.npy"


def load_celeba(split="train", size=64, n=None, resize="stretch", root=DEFAULT_ROOT, download=True, cache=True,
                workers=8):
    """Las `n` primeras imágenes (todas si es None) de `split`, uint8 (N, 3, size, size)."""
    if resize not in RESIZE:
        raise ValueError(f"resize desconocido: {resize!r} (opciones: {RESIZE})")
    if n is not None and n < 1:
        raise ValueError(f"n debe ser positivo o None: {n!r}")
    root = ensure_celeba(Path(root), download)
    files = split_files(root, split)
    if not files:
        raise FileNotFoundError(f"la partición {split!r} de {root} está vacía")
    if n is not None:
        if n > len(files):
            raise ValueError(f"se piden {n} imágenes de {split!r} y solo hay {len(files)}")
        files = files[:n]
    stored = _cache_path(root, split, size, resize, files)
    if cache and stored.exists():
        return torch.from_numpy(np.load(stored))
    with ThreadPoolExecutor(workers) as pool:
        images = np.stack(list(pool.map(lambda p: _load_one(p, size, resize), files)))
    if cache:
        stored.parent.mkdir(parents=True, exist_ok=True)
        tmp = stored.with_name(stored.stem + ".tmp.npy")          # np.save añade .npy si no lo lleva
        np.save(tmp, images)
        tmp.replace(stored)
    return torch.from_numpy(images)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepara CelebA: comprueba los datos y guarda las imágenes redimensionadas.")
    parser.add_argument("--root", type=str, default=str(DEFAULT_ROOT))
    parser.add_argument("--size", type=int, nargs="+", default=[64], help="Lados n de las imágenes n x n")
    parser.add_argument("--resize", choices=RESIZE, default="stretch")
    parser.add_argument("--n-train", type=int, default=10000, help="Imágenes de entrenamiento (GSNR usa 10 000)")
    parser.add_argument("--n-val", type=int, default=1000)
    parser.add_argument("--n-test", type=int, default=None, help="Por defecto, todo el test oficial")
    parser.add_argument("--no-download", action="store_true", help="No intenta la descarga con torchvision")
    args = parser.parse_args()
    for size in args.size:
        for split, n in (("train", args.n_train), ("val", args.n_val), ("test", args.n_test)):
            x = load_celeba(split, size, n, args.resize, args.root, download=not args.no_download)
            print(f"{split:5s} {size:3d} x {size:<3d} {tuple(x.shape)} listo", flush=True)

"""Entrena un método de la comparación TSNR (B1, B3, T1, T2, G o tsnr_f).

    y = A x + w,   x_hat = modelo(y),   pérdida por componente de Hodge
    en el espacio nulo (o el error en los modos de S para la línea base GSNR)

El modelo directo y la red son los de GSNR: A es uno de sus operadores de
medida (por defecto la super-resolución x4), el ruido w va en las medidas, y
la red es su `UNetLeon` (C = 64) sobre x0 = A^T y. La
reconstrucción es la de TSNR: x_hat = A^+ y + sum_j P_N Pi_j G_j(x0).

Presupuesto por pasos (no por épocas), Adam con scheduler de coseno, y cada
`eval_every` pasos una evaluación sobre validación. En la carpeta de la
corrida quedan:

    config.yaml    configuración completa
    best.pt        pesos del mejor modelo por NRMSE de validación
    last.pt        punto de control para reanudar (se borra al terminar)
    history.yaml   historial de validación
    curves.png     curvas de entrenamiento
    summary.yaml   resumen; su presencia marca la corrida como terminada

En una terminal se ve una barra de progreso (tqdm) con los pasos; si la salida
va a un archivo, como en `experiments.py`, solo quedan las líneas de validación.

El conjunto de test no se usa aquí: solo lo lee eval.py.

Con `data.dataset: celeba` (configs/celeba/) la señal es una imagen RGB, una
0-cocadena: los mismos operadores canal a canal, la descomposición de Hodge de
k=0 (parte coexacta y media por canal, `tsnr.hodge.scalar`) y el presupuesto
por épocas de GSNR (`train.epochs`). Ahí TSNR se reduce a GSNR: es el control
de escala, no donde se esperan ganancias.

`method: tsnr_f` (TSNR-F, solo con imágenes) cambia dónde trabaja la red, no el
protocolo: la misma `UNetLeon` a la resolución de las medidas, con los canales de
entrada y salida de la capa fibrada del operador (`tsnr.tsnr_f`), y la misma
pérdida, datos, ruido y semillas que TSNR. La entrada de la red la fija la capa:
`model.input` no le llega.

Uso:
    python train.py --config configs/T2.yaml
    python train.py --config configs/B1.yaml --set data.kind=coupled train.seed=1
    python train.py --config configs/T2.yaml --resume      # continúa o salta si ya terminó
    python train.py --config configs/celeba/sr4_128.yaml   # CelebA, super-resolución x4 a 128 x 128
    python train.py --config configs/celeba/sr4_128.yaml --set method=tsnr_f      # lo mismo con TSNR-F
"""
import argparse
import copy
import math
import sys
import time
from pathlib import Path

import torch
import yaml
from tqdm import tqdm

from tsnr.data import celeba
from tsnr.data.cifar import DEFAULT_ROOT, KINDS, CIFARFields
from tsnr.hodge.projectors import TorusHodge
from tsnr.hodge.scalar import ScalarHodge
from tsnr.losses import (REG_MODES, WEIGHTINGS, CoefficientLoss, FilteredLoss, HodgeNullLoss, NullLoss, SmoothReg,
                         TotalLoss, component_variances)
from tsnr.metrics import MetricMeter, count_parameters, signal_metrics
from tsnr.models.heads import INPUTS, TRAINED, build_model, reconstruct
from tsnr.operators.blur import GaussianBlur
from tsnr.operators.hadamard import HadamardCS
from tsnr.operators.kspace import KSpaceMask, random_mask, variable_density_mask
from tsnr.operators.sampling import PointSampling, bayer_mask, mosaic_mask, random_edge_mask
from tsnr.operators.superres import Downsampling
from tsnr.spectral import chebfilter
from tsnr.spectral.graphmodes import BOUNDARIES, GraphNullModes
from tsnr.spectral.imagemodes import ChannelNullModes, FullNullModes
from tsnr.spectral.nullmodes import SmoothNullModes
from tsnr.tsnr_f import METHOD as TSNR_F, build_tsnrf

ROOT = Path(__file__).resolve().parent
CONFIGS = ROOT / "configs"
OPERATORS = ("blur", "sr", "mosaic", "cs", "kspace", "points")
DATASETS = ("cifar", "celeba")
IMAGE_OPERATORS = ("blur", "sr", "mosaic", "cs")       # los modelos directos de GSNR, sobre imágenes
FILTERED_HEADS = ("T1", "T2")                          # métodos cuyas cabezas admiten un filtro h_j(T)
HEADS = ("all", "auto")                                # model.heads: todas, o las que deja la física del dato
IMAGE_METHODS = ("B1", "T2", "G", "GC")                # con k=0 no hay cabeza gradiente que apagar (B3, T1)
# TSNR-F (`tsnr.tsnr_f`) va aparte: es solo de imágenes, su red trabaja a la resolución de las medidas y
# no comparte las cabezas ni el número de parámetros de los métodos de `TRAINED`.
# Valor que tenían, cuando aún no existían como opción, las claves que hoy
# tienen otro valor por defecto: así se leen las corridas guardadas antes.
LEGACY = {"operator": {"type": "kspace"}, "model": {"input": "pinv"}}


# --------------------------------------------------------------------------
# Configuración
# --------------------------------------------------------------------------

def _merge(base, new):
    out = copy.deepcopy(base)
    for k, v in new.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def _read(path):
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("base", None)
    return _merge(_read(path.parent / base), cfg) if base else cfg


def load_config(path=None, overrides=()):
    """Lee un YAML (con herencia `base:`) sobre configs/base.yaml y aplica
    sustituciones `clave.subclave=valor` (el valor se interpreta como YAML)."""
    cfg = _read(CONFIGS / "base.yaml")
    if path is not None:
        cfg = _merge(cfg, _read(path))
    for item in overrides:
        key, _, value = item.partition("=")
        node, *rest = key.split(".")
        target = cfg
        for part in [node, *rest][:-1]:
            if not isinstance(target.get(part), dict):
                raise KeyError(f"clave de configuración desconocida: {key!r}")
            target = target[part]
        leaf = key.split(".")[-1]
        if leaf not in target:
            raise KeyError(f"clave de configuración desconocida: {key!r}")
        target[leaf] = yaml.safe_load(value)
    validate(cfg)
    return cfg


def validate(cfg):
    if cfg["method"] not in (*TRAINED, TSNR_F):
        raise ValueError(f"método no entrenable: {cfg['method']!r} (opciones: {(*TRAINED, TSNR_F)})")
    if cfg["data"]["kind"] not in KINDS:
        raise ValueError(f"conjunto desconocido: {cfg['data']['kind']!r} (opciones: {KINDS})")
    if cfg["operator"]["type"] not in OPERATORS:
        raise ValueError(f"operador desconocido: {cfg['operator']['type']!r} (opciones: {OPERATORS})")
    if cfg["gsnr"]["graph"] not in BOUNDARIES:
        raise ValueError(f"grafo desconocido: {cfg['gsnr']['graph']!r} (opciones: {BOUNDARIES})")
    limit = cfg["gsnr"].get("max_pixels")
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise ValueError(f"gsnr.max_pixels debe ser un entero positivo o null: {limit!r}")
    if cfg["model"]["input"] not in INPUTS:
        raise ValueError(f"entrada de la red desconocida: {cfg['model']['input']!r} (opciones: {INPUTS})")
    if cfg["operator"]["noise_std"] < 0:
        raise ValueError(f"noise_std no puede ser negativo: {cfg['operator']['noise_std']!r}")
    d, t, ch = cfg["data"], cfg["train"], cfg["cheb"]
    if ch["filter"] not in chebfilter.FILTERS:
        raise ValueError(f"filtro desconocido: {ch['filter']!r} (opciones: {chebfilter.FILTERS})")
    if ch["laplacian"] not in chebfilter.LAPLACIANS:
        raise ValueError(f"laplaciano desconocido: {ch['laplacian']!r} (opciones: {chebfilter.LAPLACIANS})")
    if ch["cutoff"] != "auto" and not isinstance(ch["cutoff"], (int, float)):
        raise ValueError(f"cheb.cutoff debe ser un número o auto: {ch['cutoff']!r}")
    if int(ch["degree"]) != ch["degree"] or ch["degree"] < 1:
        raise ValueError(f"cheb.degree debe ser un entero positivo: {ch['degree']!r}")
    if ch["heads"] and cfg["method"] not in FILTERED_HEADS:
        raise ValueError(f"cheb.heads pone un filtro en cada cabeza de TSNR {FILTERED_HEADS}; "
                         f"el método {cfg['method']} no tiene cabezas por modo")
    if ch["laplacian"] == "component" and not ch["heads"]:
        raise ValueError("cheb.laplacian=component da a cada cabeza de TSNR la parte del laplaciano de su tipo: "
                         "necesita cheb.heads=true con T1 o T2")
    if cfg["model"]["heads"] not in HEADS:
        raise ValueError(f"model.heads desconocido: {cfg['model']['heads']!r} (opciones: {HEADS})")
    if cfg["model"]["heads"] != "all" and cfg["method"] != "T2":
        raise ValueError(f"model.heads elige las cabezas de TSNR (T2); el método {cfg['method']} no las tiene")
    if ch["learnable"] and not (cfg["method"] == "GC" or ch["heads"]):
        raise ValueError("cheb.learnable necesita un filtro que aprender: method=GC, o cheb.heads=true con T1 o T2")
    if cfg["loss"]["weighting"] not in WEIGHTINGS:
        raise ValueError(f"ponderación desconocida: {cfg['loss']['weighting']!r} (opciones: {WEIGHTINGS})")
    if cfg["loss"]["weighting"] != "fixed" and cfg["method"] in ("G", "GC"):
        raise ValueError(f"loss.weighting pondera las componentes de Hodge de la pérdida, y el método "
                         f"{cfg['method']} no la separa en componentes")
    if d["dataset"] not in DATASETS:
        raise ValueError(f"conjunto de datos desconocido: {d['dataset']!r} (opciones: {DATASETS})")
    if cfg["method"] == TSNR_F and d["dataset"] != "celeba":
        raise ValueError(f"{TSNR_F} solo está definido para imágenes (data.dataset: celeba) con los operadores "
                         f"{IMAGE_OPERATORS}")
    if d["dataset"] == "celeba":
        if cfg["operator"]["type"] not in IMAGE_OPERATORS:
            raise ValueError(f"con imágenes el operador debe ser uno de {IMAGE_OPERATORS}: "
                             f"{cfg['operator']['type']!r}")
        if cfg["method"] not in (*IMAGE_METHODS, TSNR_F):
            raise ValueError(f"con imágenes (k=0) el método debe ser uno de {(*IMAGE_METHODS, TSNR_F)}: "
                             f"{cfg['method']!r}")
        if d["resize"] not in celeba.RESIZE:
            raise ValueError(f"resize desconocido: {d['resize']!r} (opciones: {celeba.RESIZE})")
    for key in ("epochs", "eval_epochs"):
        if t[key] is not None and (int(t[key]) != t[key] or t[key] < 1):
            raise ValueError(f"train.{key} debe ser un entero positivo o null: {t[key]!r}")
    if t["eval_epochs"] is not None and t["epochs"] is None:
        raise ValueError("train.eval_epochs solo tiene sentido con train.epochs")


def complete_config(cfg):
    """Rellena las claves que le falten a `cfg` (corridas guardadas antes de que
    existiera una opción): con `LEGACY` si la opción ha cambiado de valor por
    defecto desde entonces, y con configs/base.yaml en otro caso."""
    return _merge(_merge(_read(CONFIGS / "base.yaml"), LEGACY), cfg)


def read_run_config(run):
    """Configuración guardada de una corrida, completada con los valores por defecto."""
    with open(Path(run) / "config.yaml", encoding="utf-8") as f:
        return complete_config(yaml.safe_load(f))


# --------------------------------------------------------------------------
# Piezas: datos, operador, modelo, pérdida
# --------------------------------------------------------------------------

def pick_device(name):
    if str(name).startswith("cuda") and not torch.cuda.is_available():
        print("aviso: CUDA no está disponible en este entorno; se usa la CPU")
        return torch.device("cpu")
    return torch.device(name)


def is_image(cfg):
    """True si la señal es una imagen (0-cocadena) y no un campo en las aristas."""
    return cfg["data"]["dataset"] == "celeba"


def channels(cfg):
    """Canales de la señal: 3 (RGB) para una imagen, 2 (ux, uy) para un campo."""
    return 3 if is_image(cfg) else 2


def as_signal(x):
    """Lote listo para la red: las imágenes guardadas en uint8 pasan a float32 en [0, 1]."""
    return celeba.to_float(x)


def load_fields(cfg, split, device=None, root=DEFAULT_ROOT):
    """Todas las señales de una partición: campos (N, 2, 32, 32) de CIFAR-10 o
    imágenes de CelebA (N, 3, n, n) en uint8 (ver `as_signal`)."""
    d = cfg["data"]
    if is_image(cfg):
        n = {"train": d["n_pool"], "val": d["n_val"], "test": d["n_test"]}[split]
        x = celeba.load_celeba(split, d["size"], n, d["resize"], d["root"] or celeba.DEFAULT_ROOT)
        return x if device is None else x.to(device)
    if d["size"] != 32:
        raise ValueError(f"los campos de CIFAR-10 son de 32 x 32, no de {d['size']}")
    return CIFARFields(split, d["kind"], d["margin"], d["chroma"], d["grad_fraction"], root=root).tensor(device)


def train_subset(n_total, n_train, seed):
    """Índices de los `n_train` campos de entrenamiento de la semilla `seed`.

    Depende solo de la semilla: todos los métodos ven el mismo subconjunto.
    """
    if n_train is None or n_train >= n_total:
        return torch.arange(n_total)
    return torch.randperm(n_total, generator=torch.Generator().manual_seed(1000 + seed))[:n_train]


def gsnr_modes(cfg):
    modes = cfg["gsnr"]["modes"]
    if modes == "auto":
        return ("c",) if cfg["data"]["kind"] == "sol" else ("g", "c")
    return tuple(modes)


def build_mask(cfg):
    o, n = cfg["operator"], cfg["data"]["size"]
    if o["mask"] == "uniform":
        return random_mask(n, n, o["fraction"], seed=o["mask_seed"])
    if o["mask"] == "variable":
        return variable_density_mask(n, n, o["fraction"], seed=o["mask_seed"])
    raise ValueError(f"tipo de máscara desconocido: {o['mask']!r}")


def build_operator(cfg, device):
    """-> (op, hodge, S): operador de medida, Hodge y (solo para G) los modos de S.

    operator.type, los modelos directos de GSNR:
        blur    desenfoque gaussiano de desviación `sigma` (deblurring), con el
                espacio nulo definido por la SVD truncada en `rcond`
        sr      super-resolución: submuestreo espacial por `factor`
        mosaic  una arista por sitio en tablero de ajedrez (demosaicing)
        cs      primeras filas de Hadamard, la fracción `cs_ratio` (compressed sensing)
    y los propios de TSNR:
        kspace  submuestreo en espacio k (la misma máscara en ux y uy)
        points  subconjunto aleatorio de aristas (`fraction`, `mask_seed`)
    Con blur y kspace, P_N es una máscara de Fourier y S se aplica por FFT sobre
    los modos de Hodge elegidos; con los demás es la S de GSNR (modos nulos más
    suaves del grafo, densa).
    """
    o, g, n = cfg["operator"], cfg["gsnr"], cfg["data"]["size"]
    if is_image(cfg):
        return build_image_operator(cfg, device)
    hodge, S = TorusHodge(n, n), None
    if o["type"] in ("blur", "kspace"):
        if o["type"] == "blur":
            op = GaussianBlur((n, n), o["sigma"], o["rcond"])
            mask = op.measured
        else:
            mask = build_mask(cfg)
            op = KSpaceMask(mask)
        if cfg["method"] == "G":
            S = SmoothNullModes(mask, g["p"], gsnr_modes(cfg))
    else:
        if o["type"] == "sr":
            if n % o["factor"]:
                raise ValueError(f"el factor {o['factor']} no divide al lado de la malla ({n})")
            op = Downsampling(o["factor"], o["sr_mode"])
        elif o["type"] == "mosaic":
            op = PointSampling(mosaic_mask(n, n))
        elif o["type"] == "cs":
            op = HadamardCS((n, n), o["cs_ratio"])
        else:
            op = PointSampling(random_edge_mask(n, n, o["fraction"], o["mask_seed"]))
        if cfg["method"] == "G":
            if g["modes"] != "auto":
                raise ValueError("gsnr.modes solo se puede elegir con los operadores blur y kspace")
            S = GraphNullModes(op, (n, n), g["p"], g["graph"])
    return op.to(device), hodge.to(device), None if S is None else S.to(device)


def build_image_operator(cfg, device):
    """`build_operator` para imágenes (k=0): los cuatro modelos directos de GSNR
    canal a canal, la descomposición de Hodge de 0-cocadenas y, para G, la S
    de GSNR: densa sobre el grafo de `graph` (una autodescomposición por canal)
    o, con `gsnr.p: 1`, entera y sin matrices (S^T S = P_N)."""
    o, g, gr, n = cfg["operator"], cfg["gsnr"], cfg["graph"], cfg["data"]["size"]
    hodge = ScalarHodge(n, n, gr["neighbors"], gr["boundary"])
    if o["type"] == "sr":
        if n % o["factor"]:
            raise ValueError(f"el factor {o['factor']} no divide al lado de la imagen ({n})")
        op = Downsampling(o["factor"], o["sr_mode"])
    elif o["type"] == "blur":
        op = GaussianBlur((n, n), o["sigma"], o["rcond"])
    elif o["type"] == "mosaic":
        op = PointSampling(bayer_mask(n, n))
    elif o["type"] == "cs":
        op = HadamardCS((n, n), o["cs_ratio"])
    else:
        raise ValueError(f"con imágenes el operador debe ser uno de {IMAGE_OPERATORS}: {o['type']!r}")
    S = None
    if cfg["method"] == "G":
        if g["modes"] != "auto":
            raise ValueError("gsnr.modes solo se puede elegir con los operadores blur y kspace sobre campos")
        if g["p"] >= 1:                              # todos los modos nulos: no hay nada que autodescomponer
            S = FullNullModes(op.to(device), (n, n), channels(cfg), gr["neighbors"], gr["boundary"])
        else:
            S = ChannelNullModes(op.to(device), (n, n), channels(cfg), g["p"], gr["neighbors"], gr["boundary"],
                                 max_dense=g.get("max_pixels"))
    return op.to(device), hodge.to(device), None if S is None else S.to(device)


def active_modes(cfg, hodge):
    """Cabezas de Hodge que usa el método de `cfg`: T1 no tiene la gradiente, y T2 con
    `model.heads: auto` tampoco cuando el campo es solenoidal (Pi_g x = 0: la física apaga ese tipo)."""
    off = cfg["method"] == "T1" or (cfg["method"] == "T2" and cfg["model"]["heads"] == "auto"
                                    and not is_image(cfg) and cfg["data"]["kind"] == "sol")
    return tuple(j for j in hodge.modes if not (off and j == "g"))


def build_filter(cfg, op, hodge, learnable=False, mode=None):
    """Filtro de Chebyshev de `cheb`: F = P_N h(T) P_N sobre el laplaciano de `hodge`, la identidad o,
    con `cheb.laplacian: component`, la parte del laplaciano del tipo `mode`."""
    c, n = cfg["cheb"], cfg["data"]["size"]
    return chebfilter.build_filter(op, hodge, c["laplacian"], c["filter"], c["tau"], c["cutoff"], c["width"],
                                   c["degree"], learnable, p=cfg["gsnr"]["p"], shape=(channels(cfg), n, n),
                                   mode=mode)


def build_loss(cfg, op, hodge, S=None):
    lo = cfg["loss"]
    weights = {j: w for j, w in lo["weights"].items() if j in hodge.modes}      # con k=0 no hay modo g
    if cfg["method"] == "G":
        data = CoefficientLoss(S)
    elif cfg["method"] == "GC" and cfg["cheb"]["learnable"]:
        data = NullLoss(op)                         # con el filtro entrenable, el objetivo filtrado se iría a cero
    elif cfg["method"] == "GC":                     # el análogo sin autovectores: error visto a través del filtro
        data = FilteredLoss(op, build_filter(cfg, op, hodge))
    else:
        data = HodgeNullLoss(op, hodge, weights, lo["weighting"])
    reg = None
    if lo["lam"]:
        reg = SmoothReg(op, hodge, lo["tau"], modes=tuple(j for j in REG_MODES if j in hodge.modes),
                        degree=lo["cheb_degree"], lmax=hodge.lmax)
    return TotalLoss(data, reg, lo["lam"])


@torch.no_grad()
def fit_loss_weights(criterion, op, hodge, x, subset, limit=2048, batch_size=256):
    """Con `loss.weighting: variance`, mide en (hasta `limit`) señales del subconjunto de entrenamiento la
    varianza de cada componente y se la da a la pérdida. Depende solo de los datos y de la semilla del
    subconjunto: al reanudar sale lo mismo. Con otra ponderación no hace nada."""
    data = criterion.data
    if getattr(data, "weighting", "fixed") != "variance":
        return None
    index = subset.sort().values[:limit].to(x.device)
    sums = {j: 0.0 for j in hodge.modes}
    for s in range(0, len(index), batch_size):
        xb = as_signal(x[index[s:s + batch_size]])
        for j, v in component_variances(op, hodge, xb).items():
            sums[j] += v * len(xb)
    data.set_variances({j: v / len(index) for j, v in sums.items()})
    return data.variances


def build_net(cfg, op, hodge, S=None):
    """Red del método de `cfg`, con el ancho, el relleno y la entrada configurados."""
    m = cfg["model"]
    if cfg["method"] == TSNR_F:                         # la misma UNetLeon, con los canales de la capa fibrada
        return build_tsnrf(op, channels(cfg), m["base_channel"], m["padding"])
    learn = cfg["cheb"]["learnable"]
    filt = build_filter(cfg, op, hodge, learn) if cfg["method"] == "GC" else None
    return build_model(cfg["method"], op, hodge, S, m["base_channel"], m["padding"], m["input"], channels(cfg),
                       filt=filt, head_filters=head_filters(cfg, op, hodge),
                       active=active_modes(cfg, hodge) if cfg["method"] == "T2" else None)


def head_filters(cfg, op, hodge):
    """Con `cheb.heads`, un filtro h_j(T) por cabeza activa de T1 o T2 -> {modo: filtro}; si no, None.

    La cabeza armónica no lleva: el laplaciano se anula en el espacio armónico
    y allí h(T) sería una constante.
    """
    if not cfg["cheb"]["heads"] or cfg["method"] not in FILTERED_HEADS:
        return None
    return {j: build_filter(cfg, op, hodge, cfg["cheb"]["learnable"], mode=j)
            for j in active_modes(cfg, hodge) if j != "h"}


def filter_responses(model, points=9):
    """Respuesta h(lambda) de los filtros de Chebyshev del modelo en `points` autovalores de 0 a lmax
    -> {nombre: {"lambda": [...], "h": [...]}}; vacío si el modelo no tiene filtros."""
    filters = {}
    if hasattr(model, "filter"):
        filters["h"] = model.filter
    for j, f in getattr(getattr(model, "layer", None), "filters", {}).items():
        filters[f"h_{j}"] = f
    out = {}
    for name, f in filters.items():
        lam = torch.linspace(0, f.lmax, points, dtype=torch.float64)
        out[name] = {"lambda": [round(float(v), 4) for v in lam], "h": [round(float(v), 5) for v in f.response(lam)]}
        if getattr(f, "cutoff", None) is not None:           # escalón: el corte (dado o calibrado al p de GSNR)
            out[name]["cutoff"] = round(f.cutoff, 4)
    return out


def measure(op, x, noise_std=0.0, generator=None):
    """y = A x + w: ruido blanco de desviación `noise_std` en las medidas (ec. 1 de GSNR)."""
    return op.measure(x, noise_std, generator)


@torch.no_grad()
def evaluate(method, model, op, hodge, x, noise_std=0.0, noise_seed=0, criterion=None, batch_size=100,
             device=None, oracle=None):
    """Métricas medias de `method` sobre los campos `x` (ruido fijo por semilla).

    `oracle`: función (x, y) -> x_hat que sustituye al método. Sirve para medir
    techos que usan la señal verdadera (p. ej. A^+ y + P_N x), no para reconstruir.

    El lote de 100 mantiene cada proceso cerca de 1,3 GB de GPU con la red de
    GSNR (C = 64); con lotes de evaluación mucho mayores, varias corridas en
    paralelo dejan de caber en 8 GB. `device`: si `x` no cabe en la GPU (el
    test de CelebA a 128 x 128), se deja en la CPU y cada lote se mueve aquí."""
    if model is not None:
        model.eval()
    device = x.device if device is None else torch.device(device)
    gen = torch.Generator(device=device).manual_seed(noise_seed)
    meter, loss, n = MetricMeter(), 0.0, 0
    for s in range(0, len(x), batch_size):
        xb = as_signal(x[s:s + batch_size].to(device))
        y = measure(op, xb, noise_std, gen)
        x_hat = reconstruct(method, model, op, y) if oracle is None else oracle(xb, y)
        meter.update(signal_metrics(op, hodge, x_hat, xb, y))
        if criterion is not None:
            loss, n = loss + float(criterion(x_hat, xb)) * len(xb), n + len(xb)
    out = meter.mean()
    if criterion is not None:
        out["loss"] = loss / n
    return out


class BatchSampler:
    """Lotes de índices por épocas barajadas sin repetición, con estado guardable."""

    def __init__(self, indices, batch_size, seed):
        self.indices = indices.cpu()
        self.batch_size = min(batch_size, len(indices))
        self.generator = torch.Generator().manual_seed(seed)
        self.order, self.pos = None, 0

    def next(self):
        if self.order is None or self.pos + self.batch_size > len(self.order):
            self.order = self.indices[torch.randperm(len(self.indices), generator=self.generator)]
            self.pos = 0
        batch = self.order[self.pos:self.pos + self.batch_size]
        self.pos += self.batch_size
        return batch

    def state_dict(self):
        return {"generator": self.generator.get_state(), "order": self.order, "pos": self.pos}

    def load_state_dict(self, state):
        self.generator.set_state(state["generator"].cpu())
        self.order, self.pos = state["order"].cpu(), state["pos"]


def budget(cfg, n_train):
    """-> (pasos totales, pasos entre evaluaciones).

    Por pasos (`train.steps`, `train.eval_every`) o, si `train.epochs` no es
    null, por épocas como GSNR: una época son `n_train // batch_size` lotes
    (los que da `BatchSampler` antes de volver a barajar).
    """
    t = cfg["train"]
    if t["epochs"] is None:
        return t["steps"], t["eval_every"]
    per_epoch = max(1, n_train // min(t["batch_size"], n_train))
    every = per_epoch * t["eval_epochs"] if t["eval_epochs"] is not None else t["eval_every"]
    return per_epoch * t["epochs"], every


def learning_rate(cfg, step, total=None):
    """Tasa de aprendizaje del paso `step` (1..total; por defecto, `train.steps`)."""
    t = cfg["train"]
    if t["scheduler"] == "constant":
        return t["lr"]
    if t["scheduler"] == "cosine":                      # de lr a 0 a lo largo del presupuesto
        return t["lr"] * 0.5 * (1 + math.cos(math.pi * (step - 1) / (total or t["steps"])))
    raise ValueError(f"scheduler desconocido: {t['scheduler']!r}")


# --------------------------------------------------------------------------
# Entrenamiento
# --------------------------------------------------------------------------

def operator_tag(o):
    """Partes del nombre que identifican al operador de medida."""
    if o["type"] == "blur":
        return [f"blur{o['sigma']}", f"rc{o['rcond']}"]
    if o["type"] == "kspace":
        return [f"f{o['fraction']}", ("mask" if o["mask"] == "uniform" else "vdmask") + str(o["mask_seed"])]
    if o["type"] == "sr":
        return [f"sr{o['factor']}" + ("" if o["sr_mode"] == "average" else "dec")]
    if o["type"] == "mosaic":
        return ["mosaic"]
    if o["type"] == "cs":
        return [f"cs{o['cs_ratio']}"]
    return [f"pts{o['fraction']}", f"mask{o['mask_seed']}"]


def input_matters(o):
    """True si A^T y y A^+ y son entradas distintas para la red (A no es una isometría parcial)."""
    return o["type"] == "blur" or (o["type"] == "sr" and o["sr_mode"] == "average")


def run_name(cfg):
    """Nombre de la carpeta: método, datos, tamaño, red, operador y semillas."""
    d, o, m, t = cfg["data"], cfg["operator"], cfg["model"], cfg["train"]
    parts = [cfg["method"], d["kind"], f"n{d['size']}", f"tr{d['n_train'] or 'all'}",
             f"w{m['base_channel']}", m["padding"], *operator_tag(o)]
    if is_image(cfg):                                    # el conjunto en vez del tipo de campo
        parts[1] = "celeba" + ("" if d["resize"] == "stretch" else "crop")
        parts[3] = f"tr{d['n_train'] or d['n_pool']}"
    if o["noise_std"]:
        parts.append(f"noise{o['noise_std']}")
    if m["input"] == "pinv" and input_matters(o):
        parts.append("pinvin")
    if cfg["method"] == "G":
        parts.append(f"p{cfg['gsnr']['p']}")
        if is_image(cfg):
            parts += graph_tag(cfg)
        elif o["type"] not in ("blur", "kspace") and cfg["gsnr"]["graph"] != "periodic":
            parts.append(cfg["gsnr"]["graph"])
    if cfg["method"] == "GC" or (cfg["cheb"]["heads"] and cfg["method"] in FILTERED_HEADS):
        parts += [("" if cfg["method"] == "GC" else "hf") + cheb_tag(cfg),
                  *(graph_tag(cfg) if is_image(cfg) and cfg["cheb"]["laplacian"] != "identity" else [])]
    if cfg["method"] == "T2" and cfg["model"]["heads"] == "auto" and not is_image(cfg) and cfg["data"]["kind"] == "sol":
        parts.append("nog")                              # la física ha apagado la cabeza gradiente
    if cfg["loss"]["lam"]:
        parts.append(f"lam{cfg['loss']['lam']}")
    if cfg["loss"]["weighting"] != "fixed":
        parts.append({"variance": "wvar", "uncertainty": "wunc"}[cfg["loss"]["weighting"]])
    return "_".join(parts + [f"seed{t['seed']}"])


def graph_tag(cfg):
    """Partes del nombre que identifican el grafo de L_0 (k=0) cuando no es el de por defecto."""
    g = cfg["graph"]
    return (["8nn"] if g["neighbors"] == 8 else []) + (["periodic"] if g["boundary"] == "periodic" else [])


def cheb_tag(cfg):
    """Parte del nombre que identifica el filtro de Chebyshev: forma, parámetro, grado y laplaciano."""
    c = cfg["cheb"]
    cut = f"p{cfg['gsnr']['p']}" if c["cutoff"] == "auto" else c["cutoff"]         # calibrado al p de GSNR
    shape = {"heat": f"heat{c['tau']}", "step": f"step{cut}w{c['width']}", "identity": "id"}[c["filter"]]
    return (f"cheb{shape}d{c['degree']}" + {"identity": "LI", "component": "Lj", "graph": ""}[c["laplacian"]]
            + ("learn" if c["learnable"] else ""))


def run_dir(cfg):
    return Path(cfg["out"]) / run_name(cfg)


def uses_gsnr(cfg):
    """¿Cambia `gsnr` la corrida? Solo con la S de GSNR (G) y con los filtros que se calibran a su p
    (GC y `cheb.heads`): a TSNR y a la red de espacio nulo esas claves no les llegan."""
    return cfg["method"] in ("G", "GC") or bool(cfg["cheb"]["heads"])


def _same_experiment(a, b):
    def strip(c):
        c = complete_config(c)
        skip = ("device", "out") if uses_gsnr(c) else ("device", "out", "gsnr")      # p cambió de valor por defecto
        return {k: v for k, v in c.items() if k not in skip}
    return strip(a) == strip(b)


def save_curves(path, history, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    steps = [h["step"] for h in history]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    axs[0].plot(steps, [h["train_loss"] for h in history], label="entrenamiento")
    axs[0].plot(steps, [h["val_loss"] for h in history], label="validación")
    positive = all(h["train_loss"] > 0 and h["val_loss"] > 0 for h in history)      # con incertidumbre puede ser < 0
    axs[0].set(xlabel="paso", ylabel="pérdida", yscale="log" if positive else "symlog", title="Pérdida")
    axs[1].plot(steps, [h["val_nrmse"] for h in history], label="total")
    axs[1].plot(steps, [h["val_nrmse_null"] for h in history], label="espacio nulo")
    best = min(history, key=lambda h: h["val_nrmse"])
    axs[1].axvline(best["step"], color="gray", ls=":", lw=1)
    axs[1].set(xlabel="paso", ylabel="NRMSE de validación", title="Error de reconstrucción")
    for ax in axs:
        ax.grid(alpha=0.3)
        ax.legend(frameon=False)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def say(text):
    """Imprime una línea sin romper la barra de progreso, y vacía la salida (logs)."""
    tqdm.write(text)
    sys.stdout.flush()


def fit(cfg, fields=None, resume=False):
    """Entrena `cfg["method"]` y devuelve el historial de validación.

    fields : dict opcional {"train": tensor, "val": tensor} (N, 2, n, n) para no
             leer CIFAR-10 (tests).
    resume : si la corrida ya terminó, devuelve su historial sin entrenar; si
             hay un punto de control, continúa desde él. Sin `resume`, empieza
             de cero aunque existan archivos.
    """
    validate(cfg)
    t = cfg["train"]
    device = pick_device(cfg["device"])
    if fields is not None:
        cfg = _merge(cfg, {"data": {"size": fields["train"].shape[-1]}})
        if is_image(cfg):                               # las imágenes que se cargan son las que se pasan
            cfg = _merge(cfg, {"data": {"n_pool": len(fields["train"])}})
    out = run_dir(cfg)
    if resume and (out / "summary.yaml").exists():
        with open(out / "config.yaml", encoding="utf-8") as f:
            if not _same_experiment(yaml.safe_load(f), cfg):
                raise ValueError(f"{out} contiene una corrida con otra configuración")
        print(f"ya terminada, se salta: {out}")
        with open(out / "history.yaml", encoding="utf-8") as f:
            return yaml.safe_load(f)

    torch.manual_seed(t["seed"])
    if fields is None:
        fields = {s: load_fields(cfg, s, device) for s in ("train", "val")}
    x_train, x_val = fields["train"].to(device), fields["val"].to(device)
    subset = train_subset(len(x_train), cfg["data"]["n_train"], t["seed"])
    total, every = budget(cfg, len(subset))

    # Coste de la corrida, para la tabla de `eval_images.py`: lo que tarda en prepararse el método antes del
    # primer paso (la autodescomposición de la S de GSNR, la calibración del filtro) y el pico de memoria de GPU.
    setup_start = time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    op, hodge, S = build_operator(cfg, device)
    model = build_net(cfg, op, hodge, S).to(device)
    criterion = build_loss(cfg, op, hodge, S).to(device)
    variances = fit_loss_weights(criterion, op, hodge, x_train, subset)
    setup_seconds = time.time() - setup_start
    # los parámetros de la pérdida (pesos por incertidumbre) se entrenan con los de la red; por defecto no hay
    optimizer = torch.optim.Adam([*model.parameters(), *criterion.parameters()], lr=t["lr"],
                                 fused=device.type == "cuda")
    noise = cfg["operator"]["noise_std"]
    sampler = BatchSampler(subset, t["batch_size"], t["seed"])
    noise_gen = torch.Generator(device=device).manual_seed(t["seed"])

    state = {"step": 0, "history": [], "best_step": 0, "best_val": math.inf, "bad_evals": 0,
             "running": 0.0, "n_running": 0, "seconds": 0.0}
    out.mkdir(parents=True, exist_ok=True)
    if resume and (out / "last.pt").exists():
        ckpt = torch.load(out / "last.pt", map_location=device, weights_only=False)
        if not _same_experiment(ckpt["config"], cfg):
            raise ValueError(f"{out} contiene un punto de control con otra configuración")
        model.load_state_dict(ckpt["model"])
        criterion.load_state_dict(ckpt.get("criterion", criterion.state_dict()))
        optimizer.load_state_dict(ckpt["optimizer"])
        sampler.load_state_dict(ckpt["sampler"])
        noise_gen.set_state(ckpt["noise_gen"].cpu())
        state = ckpt["state"]
        print(f"se reanuda desde el paso {state['step']}: {out}")
    with open(out / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    n_params = count_parameters(model)
    label = f"celeba {cfg['data']['size']}" if is_image(cfg) else cfg["data"]["kind"]
    what = "imágenes" if is_image(cfg) else "campos"
    print(f"{cfg['method']} | {label} | {len(subset)} {what} de entrenamiento | "
          f"{n_params / 1e6:.3f} M parámetros | {total} pasos | {device} | {out}", flush=True)

    history, t0, stopped = state["history"], time.time() - state["seconds"], False
    running = torch.as_tensor(state["running"], device=device)
    # disable=None: la barra solo se dibuja si la salida de errores es una terminal
    bar = tqdm(total=total, initial=state["step"], desc=f"{cfg['method']} {label}",
               unit="paso", dynamic_ncols=True, disable=None)
    for step in range(state["step"] + 1, total + 1):
        model.train()
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(cfg, step, total)
        x = as_signal(x_train[sampler.next().to(device)])
        loss = criterion(model(measure(op, x, noise, noise_gen)), x)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        running = running + loss.detach()
        state["n_running"] += 1
        bar.update()
        if step % every and step != total:
            continue

        val = evaluate(cfg["method"], model, op, hodge, x_val, noise, criterion=criterion)
        history.append({"step": step, "lr": learning_rate(cfg, step, total), "seconds": time.time() - t0,
                        "train_loss": float(running) / state["n_running"],
                        **{f"val_{k}": v for k, v in val.items()}})
        running, state["n_running"] = torch.zeros((), device=device), 0
        improved = val["nrmse"] < state["best_val"]
        if improved:
            state.update(best_val=val["nrmse"], best_step=step, bad_evals=0)
            torch.save(model.state_dict(), out / "best.pt")
        else:
            state["bad_evals"] += 1
        parts = " ".join(f"{j} {val[f'null_{j}']:.4f}" for j in hodge.modes)
        say(f"paso {step}/{total} | pérdida {history[-1]['train_loss']:.5f} / val {val['loss']:.5f} | "
            f"NRMSE val {val['nrmse']:.4f} (nulo {val['nrmse_null']:.4f}, rango {val['nrmse_range']:.4f}; "
            f"por componente {parts}) | PSNR {val['psnr']:.2f} dB | SSIM {val['ssim']:.4f}{' *' if improved else ''}")
        bar.set_postfix_str(f"NRMSE val {val['nrmse']:.4f}, mejor {state['best_val']:.4f}")
        state.update(step=step, seconds=time.time() - t0, running=0.0)
        torch.save({"config": cfg, "model": model.state_dict(), "criterion": criterion.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "sampler": sampler.state_dict(), "noise_gen": noise_gen.get_state(), "state": state},
                   out / "last.pt")
        with open(out / "history.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(history, f, sort_keys=False)
        if t["patience"] is not None and state["bad_evals"] >= t["patience"]:
            say(f"parada temprana en el paso {step}: {t['patience']} evaluaciones sin mejorar")
            stopped = True
            break
    bar.close()

    best = next(h for h in history if h["step"] == state["best_step"])
    summary = {"run": out.name, "method": cfg["method"],
               "kind": cfg["data"]["dataset"] if is_image(cfg) else cfg["data"]["kind"],
               "n_train": int(len(subset)), "seed": t["seed"], "n_params": n_params,
               "steps_budget": total, "steps_run": history[-1]["step"], "stopped_early": stopped,
               "best_step": state["best_step"], "seconds": history[-1]["seconds"],
               "setup_seconds": round(setup_seconds, 3),
               "gpu_peak_gb": round(torch.cuda.max_memory_allocated(device) / 2**30, 3) if device.type == "cuda" else None,
               "best_val": {k[4:]: v for k, v in best.items() if k.startswith("val_")},
               "final_val": {k[4:]: v for k, v in history[-1].items() if k.startswith("val_")}}
    responses = filter_responses(model)
    if responses:                                            # forma de los filtros (aprendida o fija) al terminar
        summary["cheb_response"] = responses
    if hasattr(criterion.data, "effective_weights"):         # pesos con los que terminó cada componente
        summary["loss_weights"] = criterion.data.effective_weights()
        if variances is not None:
            summary["component_variances"] = variances
    save_curves(out / "curves.png", history, out.name)
    with open(out / "summary.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(summary, f, sort_keys=False)
    (out / "last.pt").unlink(missing_ok=True)
    print(f"mejor modelo: paso {state['best_step']}, NRMSE val {state['best_val']:.4f} | "
          f"{history[-1]['seconds']:.0f} s", flush=True)
    return history


def build_parser():
    parser = argparse.ArgumentParser(description="Entrena un método de la comparación TSNR.")
    parser.add_argument("--config", type=str, default=None, help="YAML de configs/ (por defecto, base.yaml)")
    parser.add_argument("--set", nargs="*", default=[], metavar="CLAVE=VALOR",
                        help="Sustituciones, por ejemplo data.kind=coupled train.seed=1")
    parser.add_argument("--resume", action="store_true",
                        help="Continúa desde el último punto de control (o salta si ya terminó)")
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    fit(load_config(args.config, args.set), resume=args.resume)

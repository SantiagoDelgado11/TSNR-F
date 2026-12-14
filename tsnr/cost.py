"""Coste computacional de una reconstrucción: operaciones, tiempo y memoria.

Tres medidas, de la más a la menos independiente del equipo:

    operaciones   cuántas veces se aplica cada pieza en una reconstrucción
                  (`count_operations`): la red, A^T, A^+, P_N, Pi_j, L y S^T S.
                  No depende del equipo ni del tamaño del lote.
    memoria       lo que el método guarda además de los pesos de la red
                  (`stored_bytes`): la S densa de GSNR son matrices de
                  rango x HW por canal; TSNR y GSNR-Chebyshev no guardan matrices.
    tiempo        milisegundos por imagen en el equipo donde se mide
                  (`time_call`), con calentamiento y sincronizando la GPU.

Todos los métodos comparten la red (mismo tronco, mismos parámetros), así que
la diferencia de coste entre ellos está fuera de la red: `inference_cost`
separa el tiempo de la red del de la capa de reconstrucción.

Una pieza cuenta como una unidad aunque por dentro use otras: P_N se cuenta
una vez (equivale a aplicar A y A^+, o a su forma directa cuando el operador la
tiene) y lo que llame por dentro no se vuelve a contar.
"""
import statistics
import time
from contextlib import contextmanager

import torch

OPERATIONS = ("net", "AT", "A", "pinv", "PN", "Pi", "L", "STS")
SYMBOLS = {"net": "red", "AT": "Aᵀ", "A": "A", "pinv": "A⁺", "PN": "P_N", "Pi": "Π", "L": "L", "STS": "SᵀS"}


def _targets(model, op, hodge):
    """(objeto, atributo, operación) de cada pieza que se cuenta."""
    targets = [(op, "forward", "A"), (op, "adjoint", "AT"), (op, "pinv", "pinv"), (op, "null_proj", "PN")]
    if hodge is not None:
        targets.append((hodge, "project", "Pi"))
    if model is not None:
        targets.append((model.unet, "forward", "net"))
        S = getattr(model, "S", None)
        if S is not None and not getattr(S, "matrix_free", False):     # la S entera es P_N: se cuenta como tal
            targets.append((S, "project", "STS"))
        filters = [getattr(model, "filter", None), *getattr(getattr(model, "layer", None), "filters", {}).values()]
        targets += [(f, "laplacian", "L") for f in filters if f is not None and f.laplacian is not None]
        layer = getattr(model, "layer", None)
        if hasattr(layer, "null_part"):                                # TSNR-F: A^+ y P_N en forma de fibra
            targets += [(layer, "range_part", "pinv"), (layer, "null_part", "PN")]
    return targets


@contextmanager
def count_operations(model, op, hodge=None):
    """Cuenta las piezas que se aplican dentro del bloque. -> dict {operación: veces}.

        with count_operations(model, op, hodge) as counts:
            model(y)

    Lo que una pieza llama por dentro no se cuenta (P_N no suma además A y A^+).
    Al salir, los objetos quedan como estaban.
    """
    counts, busy, patched = dict.fromkeys(OPERATIONS, 0), [False], []

    def wrap(fn, name):
        def counted(*args, **kwargs):
            if busy[0]:
                return fn(*args, **kwargs)
            counts[name] += 1
            busy[0] = True
            try:
                return fn(*args, **kwargs)
            finally:
                busy[0] = False
        return counted

    try:
        for obj, attr, name in _targets(model, op, hodge):
            had = attr in vars(obj)
            patched.append((obj, attr, had, vars(obj).get(attr)))
            object.__setattr__(obj, attr, wrap(getattr(obj, attr), name))
        yield counts
    finally:
        for obj, attr, had, old in reversed(patched):
            if had:
                object.__setattr__(obj, attr, old)
            else:
                object.__delattr__(obj, attr)


def operations_text(counts):
    """«red 1 · Aᵀ 1 · A⁺ 1 · Π 2 · P_N 2»: solo las piezas que se usan."""
    return " · ".join(f"{SYMBOLS[k]} {counts[k]}" for k in OPERATIONS if counts.get(k)) or "—"


def stored_bytes(module):
    """Bytes de los tensores fijos (no entrenables) de `module`: matrices de S, máscaras, coeficientes."""
    if module is None:
        return 0
    seen, total = set(), 0
    for b in module.buffers():
        if b.data_ptr() not in seen:
            seen.add(b.data_ptr())
            total += b.numel() * b.element_size()
    return total


def parameter_bytes(module):
    return 0 if module is None else sum(p.numel() * p.element_size() for p in module.parameters())


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def time_call(fn, device, repeats=30, warmup=5):
    """Mediana de los segundos que tarda `fn()` en `repeats` repeticiones, tras `warmup` sin medir."""
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        _sync(device)
        start = time.perf_counter()
        fn()
        _sync(device)
        times.append(time.perf_counter() - start)
    return statistics.median(times)


@torch.no_grad()
def peak_extra_bytes(fn, device):
    """Memoria de GPU que `fn()` pide por encima de la ya ocupada (None en CPU)."""
    if device.type != "cuda":
        return None
    _sync(device)
    before = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    fn()
    _sync(device)
    return max(0, torch.cuda.max_memory_allocated(device) - before)


def device_name(device):
    device = torch.device(device)
    return torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"


@contextmanager
def frozen_network(model, y):
    """Dentro del bloque la red de `model` no se evalúa: devuelve su salida para `y`, ya calculada.

    Así `model(y)` cuesta solo lo que no es la red: la retroproyección, A^+ y y la capa.
    """
    out = model.unet(model.backproject(y))
    object.__setattr__(model.unet, "forward", lambda x: out)
    try:
        yield
    finally:
        object.__delattr__(model.unet, "forward")


@torch.no_grad()
def inference_cost(reconstruct, model, op, hodge, y, repeats=30, warmup=5):
    """Coste de `reconstruct(y)` sobre el lote de medidas `y`.

    reconstruct : función y -> x_hat (la red con su capa, o A^+ y si `model` es None).
    model       : la red del método, o None si no hay red.

    -> dict con
        operations        {operación: veces} por reconstrucción
        ms_per_image      tiempo total por imagen
        layer_ms_per_image  lo que no es la red (retroproyección, A^+ y y la capa de
                          reconstrucción), medido con la salida de la red ya calculada
        stored_mb         tensores fijos del método (S, máscaras, coeficientes)
        gpu_inference_gb  pesos + tensores fijos + pico de activaciones (None en CPU)
        batch             tamaño del lote medido
    """
    device, batch = y.device, y.shape[0]
    with count_operations(model, op, hodge) as counts:
        reconstruct(y)
    total = time_call(lambda: reconstruct(y), device, repeats, warmup)
    if model is None:
        layer = total
    else:
        with frozen_network(model, y):
            layer = min(total, time_call(lambda: reconstruct(y), device, repeats, warmup))
    fixed = stored_bytes(op if model is None else model)
    extra = peak_extra_bytes(lambda: reconstruct(y), device)
    return {"operations": {k: v for k, v in counts.items() if v},
            "ms_per_image": 1e3 * total / batch,
            "layer_ms_per_image": 1e3 * layer / batch,
            "stored_mb": fixed / 2**20,
            "gpu_inference_gb": None if extra is None else (parameter_bytes(model) + fixed + extra) / 2**30,
            "batch": batch}


def pareto_optimal(points, quality_tol=0.0, cost_tol=()):
    """Qué puntos no están dominados. -> lista de bool, en el mismo orden.

    points      : tuplas (calidad, coste_1, ..., coste_m): más calidad es mejor, menos coste es mejor.
    quality_tol : diferencia de calidad que cuenta como empate.
    cost_tol    : por coste, (relativa, absoluta): dos costes empatan si difieren en menos de la
                  mayor de las dos (por defecto, ninguna). Para que el ruido de la medida no decida.

    Un punto domina a otro si no es peor en nada y es mejor en algo.
    """
    tols = list(cost_tol) + [(0.0, 0.0)] * (len(points[0]) - 1 - len(cost_tol)) if points else []

    def compare(a, b, rel, floor):                          # -1: a cuesta menos; 0: empate; 1: a cuesta más
        if abs(a - b) <= max(rel * min(abs(a), abs(b)), floor):
            return 0
        return -1 if a < b else 1

    def dominates(a, b):
        signs = [compare(b[0], a[0], 0.0, quality_tol)] + [compare(x, z, *t) for x, z, t in zip(a[1:], b[1:], tols)]
        return max(signs) <= 0 and min(signs) < 0

    return [not any(dominates(q, p) for q in points if q is not p) for p in points]

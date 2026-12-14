"""Evaluación final de la comparación TSNR: tabla por semillas, curvas y ejemplos.

Es el único sitio donde se lee el conjunto de test. Para cada corrida terminada
de `results/runs` evalúa el mejor modelo por validación; B2 se evalúa con los
pesos de cada corrida de B1 y B0 (`A^+ y`) una vez por conjunto y operador. Con
el desenfoque se añade W, el filtro de Wiener con el espectro del conjunto de
entrenamiento: la línea base lineal, sin red. Las semillas se resumen como
media ± desviación típica (muestral).

Por defecto el informe compara solo GSNR (G) y TSNR (T2, la ec. 2 con las tres
cabezas), con `A^+ y` de referencia sin red (y Wiener con el desenfoque); los
demás métodos entrenados (B1, B2, B3, T1) entran con `--methods all`.

Salidas en la carpeta del informe: la tabla (`tabla_<split>.md`, con NRMSE,
PSNR, SSIM y el resto de métricas, y `.yaml` con los valores por corrida), las
curvas de entrenamiento y la comparación visual del original con cada método
(`imagenes_<conjunto>.png` y `comparacion_<conjunto>.png`; ver `plot_examples`).

Uso:
    python eval.py                                   # tabla sobre test en docs/resultados/
    python eval.py --split val --report results/val  # lo mismo sobre validación
    python eval.py --methods all                     # con todos los métodos
    python eval.py --run results/runs/<corrida>      # una sola corrida, por pantalla
"""
import argparse
import math
from collections import defaultdict
from pathlib import Path

import torch
import yaml

from tsnr.complex.grid import d0T, d1
from tsnr.data.cifar import CIFARFields
from tsnr.metrics import NAMES, count_parameters, psnr, ssim
from tsnr.models.heads import WEIGHTS_FROM, reconstruct
from tsnr.spectral.wiener import WienerFilter, cross_spectrum

from train import (ROOT, build_net, build_operator, evaluate, input_matters, load_fields, measure, operator_tag,
                   pick_device, read_run_config)

ORDER = ("B0", "W", "G", "GC", "B1", "B2", "B3", "T1", "T2", "TP")      # referencias, GSNR, variantes sin Hodge, TSNR
FIXED = ("B0", "W")       # sin entrenamiento: una fila por conjunto y condición de medida
# Junto al error global (NRMSE, PSNR, SSIM, RMSE) van siempre el del espacio nulo, el del rango y el de
# cada componente de Hodge, entera (err) y dentro del espacio nulo (nulo): docs/TSNR_como_subir_rendimiento.md, §5
SHOWN = ("nrmse", "psnr", "ssim", "rmse", "nrmse_null", "nrmse_range", "err_g", "err_c", "err_h",
         "null_g", "null_c", "null_h", "grad_ratio", "div", "residual")
SUMMARIES = ("nrmse", "psnr", "ssim")    # una tabla compacta por cada una
DIGITS = {"psnr": 2}                     # decimales (4 en las demás)
HEADERS = {"nrmse": "NRMSE", "rmse": "RMSE", "nrmse_null": "NRMSE nulo", "nrmse_range": "NRMSE rango",
           "err_g": "err g", "err_c": "err c", "err_h": "err h",
           "null_g": "nulo g", "null_c": "nulo c", "null_h": "nulo h", "grad_ratio": "|Πg x̂|/|x̂|", "div": "div", "div_err": "err div",
           "residual": "residuo", "psnr": "PSNR (dB)", "ssim": "SSIM"}
KIND_LABELS = {"sol": "(a) solenoidal", "coupled": "(b) mixto acoplado", "indep": "(c) mixto independiente"}
MAIN_PAIR = ("T2", "G")                  # la comparación del informe: TSNR frente a GSNR
# TP no es un método de `train.py`: es como salen en el informe las corridas de TSNR con un filtro
# h_j(T_j) propio por tipo de Hodge (configs/TP.yaml), para no mezclarlas con las de TSNR.
PROPOSED = "TP"
PROPOSED_PAIRS = ((PROPOSED, "G"), (PROPOSED, "T2"))      # sus dos comparaciones: con GSNR y con el TSNR de hoy
PAIRS = (MAIN_PAIR, *PROPOSED_PAIRS, ("T1", "B2"), ("T1", "B3"), ("T2", "B1"), ("T2", "T1"), ("G", "B1"))
# Lo que se enseña por defecto: las dos referencias sin red y los dos métodos que se comparan.
DEFAULT_METHODS = ("B0", "W", "G", "T2", "TP")
LABELS = {"B0": "A⁺y", "W": "Wiener", "G": "GSNR", "GC": "GSNR-Chebyshev", "T2": "TSNR",
          "TP": "TSNR propuesto"}                    # nombre en tablas y figuras


def pair_title(pair=MAIN_PAIR):
    a, b = (LABELS.get(m, m) for m in pair)
    return (f"{a} − {b}, diferencia pareada por semilla (media ± desviación). "
            f"{a} gana si NRMSE < 0, PSNR > 0 y SSIM > 0")


PAIR_TITLE = pair_title()
PAIR_NOTE = ("El veredicto sale del NRMSE: «mejor» solo si el intervalo de confianza del 95 % de la diferencia "
             "media (t de Student sobre las semillas) no contiene el cero. Con una semilla no hay veredicto; "
             "con tres el intervalo es ancho (2,5 desviaciones) y con cinco baja a 1,2.")
# t de Student, cuantil 0,975, para 1..30 grados de libertad (más allá, la normal)
T975 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
        2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042)


# --------------------------------------------------------------------------
# Una corrida
# --------------------------------------------------------------------------

def load_run(run, device):
    """-> (cfg, modelo con los mejores pesos de la corrida, op, hodge)."""
    run = Path(run)
    cfg = read_run_config(run)
    op, hodge, S = build_operator(cfg, device)
    model = build_net(cfg, op, hodge, S).to(device)
    model.load_state_dict(torch.load(run / "best.pt", map_location=device, weights_only=True))
    return cfg, model.eval(), op, hodge


def wiener_filter(cfg, op, device, train_fields=None):
    """Filtro de Wiener del desenfoque de `cfg`, con el espectro del conjunto de entrenamiento."""
    if cfg["operator"]["type"] != "blur":
        raise ValueError("el filtro de Wiener (W) solo está definido para el desenfoque")
    x = load_fields(cfg, "train", device) if train_fields is None else train_fields.to(device)
    return WienerFilter(op, cross_spectrum(x), cfg["operator"]["noise_std"]).to(device)


def report_method(cfg):
    """Método con el que una corrida sale en tablas y figuras: el suyo, salvo las de TSNR con un
    filtro propio por tipo de Hodge (`cheb.heads` con `cheb.laplacian: component`), que son `TP`."""
    c = cfg["cheb"]
    return PROPOSED if cfg["method"] == "T2" and c["heads"] and c["laplacian"] == "component" else cfg["method"]


def evaluate_run(run, split="val", method=None, device="cuda", fields=None, train_fields=None):
    """Métricas de la corrida `run` sobre `split`, con el método `method`
    (por defecto, el de la corrida; "B0" se evalúa con cualquier corrida, "B2"
    con una de B1 y "W" con cualquiera del desenfoque)."""
    device = pick_device(device)
    cfg, model, op, hodge = load_run(run, device)
    method = method or cfg["method"]
    if method not in FIXED and WEIGHTS_FROM.get(method, method) != cfg["method"]:
        raise ValueError(f"el método {method} no puede usar los pesos de una corrida de {cfg['method']}")
    if method == "B0":
        model = None
    elif method == "W":
        model = wiener_filter(cfg, op, device, train_fields)
    x = load_fields(cfg, split, device) if fields is None else fields.to(device)
    out = evaluate(method, model, op, hodge, x, cfg["operator"]["noise_std"])
    out["n_params"] = 0 if method in FIXED else count_parameters(model)
    return out


# --------------------------------------------------------------------------
# Todas las corridas
# --------------------------------------------------------------------------

def condition(cfg):
    """Etiqueta de las condiciones de medida de una corrida: operador, ruido y
    lo que cambia la red (ancho, relleno y entrada)."""
    o, m = cfg["operator"], cfg["model"]
    if o["type"] == "blur":
        label = f"desenfoque gaussiano σ={o['sigma']:g}, corte {o['rcond']:g}"
    elif o["type"] == "kspace":
        label = (f"espacio k, {'uniforme' if o['mask'] == 'uniform' else 'densidad variable'} "
                 f"{o['fraction']:.0%}, máscara {o['mask_seed']}")
    elif o["type"] == "sr":
        label = f"super-resolución ×{o['factor']}" + ("" if o["sr_mode"] == "average" else " (decimado)")
    elif o["type"] == "mosaic":
        label = "mosaico (una arista por sitio)"
    elif o["type"] == "cs":
        label = f"Hadamard {o['cs_ratio']:.0%}"
    else:
        label = f"aristas al azar {o['fraction']:.0%}, máscara {o['mask_seed']}"
    if o["noise_std"]:
        label += f", ruido {o['noise_std']}"
    label += f" · red C={m['base_channel']}, relleno {m['padding']}"
    return label + (", entrada A⁺y" if m["input"] == "pinv" and input_matters(o) else "")


def condition_slug(cfg):
    """Sufijo de archivo de las condiciones de medida de una corrida."""
    o, m = cfg["operator"], cfg["model"]
    parts = [*operator_tag(o), f"w{m['base_channel']}", m["padding"]]
    if o["noise_std"]:
        parts.append(f"noise{o['noise_std']}")
    if m["input"] == "pinv" and input_matters(o):
        parts.append("pinvin")
    return "_".join(parts)


def collect(out, split="test", device="cuda", fields=None, train_fields=None):
    """Evalúa todas las corridas terminadas de `out` sobre `split`.

    -> lista de filas {method, kind, condition, n_train, seed, run, metrics};
    `method` es el del informe (`report_method`).
    Los resultados se guardan en `metrics_<split>.yaml` dentro de cada corrida y
    se reutilizan, salvo que les falte alguna métrica de `NAMES` (guardados con
    una versión anterior): entonces se vuelven a calcular. `fields` y
    `train_fields`: dicts opcionales {kind: tensor} para no leer CIFAR-10 (los
    de entrenamiento solo los usa W).
    """
    device = pick_device(device)
    cache, train_cache, rows, fixed_done = dict(fields or {}), dict(train_fields or {}), [], set()
    for run in sorted(p for p in Path(out).iterdir() if (p / "summary.yaml").exists()):
        cfg = read_run_config(run)
        with open(run / "summary.yaml", encoding="utf-8") as f:
            summary = yaml.safe_load(f)
        kind, cond = cfg["data"]["kind"], condition(cfg)
        stored, metrics = run / f"metrics_{split}.yaml", None
        if stored.exists():
            with open(stored, encoding="utf-8") as f:
                metrics = yaml.safe_load(f)
            if not all(set(NAMES) <= set(m) for m in metrics.values()):
                metrics = None
        if metrics is None:
            if kind not in cache:
                cache[kind] = load_fields(cfg, split, device)
            methods = [cfg["method"]] + [m for m, src in WEIGHTS_FROM.items() if src == cfg["method"]] + ["B0"]
            if cfg["operator"]["type"] == "blur":
                methods.append("W")
                if kind not in train_cache:
                    train_cache[kind] = load_fields(cfg, "train", device)
            metrics = {m: evaluate_run(run, split, m, device, cache[kind], train_cache.get(kind)) for m in methods}
            with open(stored, "w", encoding="utf-8") as f:
                yaml.safe_dump(metrics, f, sort_keys=False)
        for method, m in metrics.items():
            if method in FIXED:                      # no depende de la corrida: una vez por conjunto y operador
                if (method, kind, cond) in fixed_done:
                    continue
                fixed_done.add((method, kind, cond))
                rows.append({"method": method, "kind": kind, "condition": cond, "n_train": None, "seed": None,
                             "run": None, "metrics": m})
            else:
                shown = report_method(cfg) if method == cfg["method"] else method
                rows.append({"method": shown, "kind": kind, "condition": cond, "n_train": summary["n_train"],
                             "seed": summary["seed"], "run": run.name, "metrics": m,
                             "best_step": summary["best_step"]})
    return rows


def mean_std(values):
    n = len(values)
    mean = sum(values) / n
    std = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1)) if n > 1 else 0.0
    return mean, std


def aggregate(rows):
    """-> {(kind, condition, n_train): {method: {"n": nº de semillas, métrica: (media, desviación)}}}.

    B0 y W no tienen entrenamiento: aparecen en todos los tamaños de su conjunto.
    """
    groups = defaultdict(lambda: defaultdict(list))
    sizes = defaultdict(set)
    for r in rows:
        if r["method"] not in FIXED:
            sizes[(r["kind"], r["condition"])].add(r["n_train"])
    for r in rows:
        targets = sizes[(r["kind"], r["condition"])] if r["method"] in FIXED else [r["n_train"]]
        for n in targets:
            groups[(r["kind"], r["condition"], n)][r["method"]].append(r)
    table = {}
    for key, by_method in groups.items():
        table[key] = {}
        for method in sorted(by_method, key=ORDER.index):
            rs = by_method[method]
            entry = {"n": len(rs), "seeds": sorted(r["seed"] for r in rs if r["seed"] is not None)}
            for k in rs[0]["metrics"]:
                entry[k] = mean_std([r["metrics"][k] for r in rs])
            if method not in FIXED:
                entry["best_step"] = mean_std([r["best_step"] for r in rs])
            table[key][method] = entry
    return table


def half_width(std, n):
    """Semiancho del intervalo de confianza del 95 % de la media de n diferencias (t de Student)."""
    if n < 2:
        return math.inf
    return (T975[n - 2] if n - 2 < len(T975) else 1.960) * std / math.sqrt(n)


def verdict(diffs, names=("TSNR", "GSNR")):
    """Diferencias A - B de una métrica en la que menos es mejor -> (cuántas gana A, semiancho, veredicto).

    A (o B) es «mejor» solo si el intervalo del 95 % de la diferencia media deja fuera el cero.
    """
    mean, std = mean_std(diffs)
    half = half_width(std, len(diffs))
    wins = sum(d < 0 for d in diffs)
    if len(diffs) < 2:
        return wins, half, "una sola semilla: no se puede decidir"
    if abs(mean) > half:
        return wins, half, f"{names[0] if mean < 0 else names[1]} mejor"
    return wins, half, "no se distinguen"


def paired_values(rows, metric="nrmse", pairs=PAIRS):
    """-> {(kind, condition, n_train): {"A - B": [diferencia de cada semilla]}}."""
    index = defaultdict(dict)
    for r in rows:
        if r["method"] not in FIXED:
            index[(r["kind"], r["condition"], r["n_train"], r["method"])][r["seed"]] = r["metrics"][metric]
    out = defaultdict(dict)
    for a, b in pairs:                                   # en el orden de `pairs`, no en el de las corridas
        for (kind, cond, n, method), by_seed in index.items():
            other = index.get((kind, cond, n, b))
            seeds = sorted(set(by_seed) & set(other or {}))
            if method == a and seeds:
                out[(kind, cond, n)][f"{a} - {b}"] = [by_seed[s] - other[s] for s in seeds]
    return dict(out)


def paired_differences(rows, metric="nrmse", pairs=PAIRS):
    """Diferencias pareadas por semilla (misma semilla = mismos datos de entrenamiento).

    -> {(kind, condition, n_train): {"A - B": (media, desviación, nº de pares)}};
    negativa significa que A reconstruye mejor que B.
    """
    return {key: {name: (*mean_std(d), len(d)) for name, d in by_pair.items()}
            for key, by_pair in paired_values(rows, metric, pairs).items()}



# --------------------------------------------------------------------------
# Informe: tablas, curvas y ejemplos
# --------------------------------------------------------------------------

def _pm(ms, digits=4):
    mean, std = ms
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def _cell(entry, metric, fixed):
    """Celda de la tabla: media ± desviación, o solo el valor en los métodos sin entrenamiento."""
    digits = DIGITS.get(metric, 4)
    return f"{entry[metric][0]:.{digits}f}" if fixed else _pm(entry[metric], digits)


def _pair_label(name):
    """"T2 - G" -> "TSNR − GSNR"."""
    return " − ".join(LABELS.get(m, m) for m in name.split(" - "))


def _sorted_keys(table):
    kinds = list(KIND_LABELS)
    return sorted(table, key=lambda k: (kinds.index(k[0]), k[1], k[2]))


def markdown_tables(table, diffs, split, columns=SHOWN):
    """Tabla completa en Markdown: una sección por conjunto, operador y tamaño."""
    lines = [f"# Resultados sobre {split}", "",
             "Media ± desviación típica entre semillas de entrenamiento. Las métricas se definen en "
             "`tsnr/metrics.py`; en todas menos es mejor, salvo en PSNR y SSIM, donde más es mejor. "
             "El PSNR y el SSIM toman las dos componentes del campo como canales y, como rango, el del "
             "campo verdadero de cada muestra (max - min). B0 es `A^+ y` y W (solo con el desenfoque) el "
             "filtro de Wiener con el espectro del entrenamiento: ninguno de los dos tiene red.", ""]
    for key in _sorted_keys(table):
        kind, cond, n = key
        cols = tuple(columns)
        if "ruido" in cond and "nrmse_range" not in cols:      # con ruido, el error de rango aparte
            at = cols.index("nrmse_null") + 1
            cols = cols[:at] + ("nrmse_range",) + cols[at:]
        lines += [f"## {KIND_LABELS[kind]} · {cond} · {n} campos de entrenamiento", "",
                  "| Método | Semillas | " + " | ".join(HEADERS[c] for c in cols) + " | Mejor paso | Parámetros |",
                  "|---|---|" + "---|" * (len(cols) + 2)]
        for method, e in table[key].items():
            step = f"{e['best_step'][0]:.0f}" if "best_step" in e else "—"
            lines.append(f"| {LABELS.get(method, method)} | {e['n'] if method not in FIXED else '—'} | "
                         + " | ".join(_cell(e, c, method in FIXED) for c in cols)
                         + f" | {step} | {e['n_params'][0]:.0f} |")
        if diffs.get(key):
            lines += ["", "Diferencias pareadas de NRMSE por semilla (negativo = gana el primero): "
                      + "; ".join(f"{_pair_label(name)}: {m:+.4f} ± {s:.4f}"
                                  for name, (m, s, _) in diffs[key].items()) + "."]
        lines.append("")
    return "\n".join(lines)


def summary_table(table, metric="nrmse"):
    """Tabla compacta: `metric` por método (filas) y tamaño de entrenamiento (columnas)."""
    lines = []
    by_block = defaultdict(dict)
    for (kind, cond, n), methods in table.items():
        by_block[(kind, cond)][n] = methods
    kinds = list(KIND_LABELS)
    for (kind, cond) in sorted(by_block, key=lambda k: (kinds.index(k[0]), k[1])):
        sizes = sorted(by_block[(kind, cond)])
        lines += [f"### {KIND_LABELS[kind]} · {cond}", "",
                  "| Método | " + " | ".join(f"{n} campos" for n in sizes) + " |", "|---|" + "---|" * len(sizes)]
        methods = sorted({m for n in sizes for m in by_block[(kind, cond)][n]}, key=ORDER.index)
        for m in methods:
            cells = []
            for n in sizes:
                e = by_block[(kind, cond)][n].get(m)
                cells.append("—" if e is None else _cell(e, metric, m in FIXED))
            lines.append(f"| {LABELS.get(m, m)} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def plot_curves(out, report, split_note="validación", methods=None):
    """Curvas de entrenamiento por conjunto: NRMSE de validación frente al paso
    (solo los métodos de `methods`; todos si es None)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs, slugs = defaultdict(list), {}
    for run in sorted(p for p in Path(out).iterdir() if (p / "summary.yaml").exists()):
        cfg = read_run_config(run)
        if methods is not None and report_method(cfg) not in methods:
            continue
        with open(run / "history.yaml", encoding="utf-8") as f:
            history = yaml.safe_load(f)
        with open(run / "summary.yaml", encoding="utf-8") as f:
            n = yaml.safe_load(f)["n_train"]
        runs[(cfg["data"]["kind"], condition(cfg), n, report_method(cfg))].append(history)
        slugs[condition(cfg)] = condition_slug(cfg)
    blocks = sorted({k[:2] for k in runs}, key=lambda k: (list(KIND_LABELS).index(k[0]), k[1]))
    colors = {"B0": "gray", "W": "black", "G": "C4", "B1": "C0", "B2": "C9", "B3": "C2", "T1": "C1", "T2": "C3", "GC": "C5",
              PROPOSED: "C6"}
    paths = []
    for i, (kind, cond) in enumerate(blocks):
        sizes = sorted({k[2] for k in runs if k[:2] == (kind, cond)})
        fig, axs = plt.subplots(2, len(sizes), figsize=(4.6 * len(sizes), 6.4), squeeze=False)
        for j, n in enumerate(sizes):
            for method in ORDER:
                hs = runs.get((kind, cond, n, method))
                if not hs:
                    continue
                steps = [h["step"] for h in min(hs, key=len)]      # las corridas con parada temprana son más cortas
                for row, key in enumerate(("val_nrmse", "train_loss")):
                    vals = torch.tensor([[h[key] for h in hist][:len(steps)] for hist in hs])
                    mean = vals.mean(0)
                    axs[row, j].plot(steps, mean, color=colors[method], label=LABELS.get(method, method), lw=1.4)
                    if len(hs) > 1:
                        axs[row, j].fill_between(steps, vals.min(0).values, vals.max(0).values,
                                                 color=colors[method], alpha=0.15, lw=0)
            axs[0, j].set(title=f"{n} campos de entrenamiento", ylabel=f"NRMSE de {split_note}")
            axs[1, j].set(xlabel="paso", ylabel="pérdida de entrenamiento", yscale="log")
            for row in (0, 1):
                axs[row, j].grid(alpha=0.3)
            axs[0, j].legend(frameon=False, ncol=3, fontsize=8)
        fig.suptitle(f"{KIND_LABELS[kind]} · {cond} (media y rango entre semillas)")
        fig.tight_layout()
        tag = "" if len({b[1] for b in blocks}) == 1 else f"_{slugs[cond]}"
        path = Path(report) / f"curvas_{kind}{tag}.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        paths.append(path)
    return paths


def _clean(ax):
    ax.set_xticks([])
    ax.set_yticks([])


def _save(fig, plt, path, paths):
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    paths.append(path)


def _quality(u, x):
    """Texto con el PSNR y el SSIM por muestra de `u` frente a `x`, (B, C, H, W)."""
    return [f"{float(p):.2f} dB · SSIM {float(q):.3f}" for p, q in zip(psnr(u, x), ssim(u, x))]


@torch.no_grad()
def plot_examples(out, report, split="test", device="cuda", count=3, fields=None, train_fields=None, methods=None):
    """Comparación visual, por conjunto y condición de medida: el original junto a
    la reconstrucción de cada método de `methods` (todos si es None; B2 usa los
    pesos de B1 y W solo existe con el desenfoque).

        imagenes_<conjunto>.png               la imagen de CIFAR-10 y la que se recupera de
                                              cada reconstrucción: el potencial psi del campo
                                              (la luminancia) y, en los conjuntos mixtos,
                                              también phi (la croma)
        comparacion_<conjunto>.png            las dos componentes del campo
        ejemplos_<conjunto>_rotacional.png    el campo visto por su rotacional
        ejemplos_<conjunto>_divergencia.png   ... y por su divergencia (conjuntos mixtos)

    Las dos primeras llevan el PSNR y el SSIM de cada panel (de la imagen o del
    campo, según la figura). El campo es u = rot(psi) + grad(phi) con psi y phi
    sacados de la imagen (`tsnr/data/cifar.py`), así que de un campo
    reconstruido se despejan otra vez sus potenciales (`TorusHodge.potentials`):
    eso es lo que se enseña como imagen. Ojo: despejar el potencial pesa más las
    frecuencias bajas, así que el error fino del campo se nota menos ahí.

    Usa las corridas con todas las muestras de entrenamiento y semilla 0, los
    primeros campos de `split` y el ruido de medida de cada condición. Con
    `fields` (tests) no hay imágenes de CIFAR-10 que enseñar: esa columna se omite.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    device = pick_device(device)
    chosen, labels = defaultdict(dict), {}
    for run in sorted(p for p in Path(out).iterdir() if (p / "summary.yaml").exists()):
        cfg = read_run_config(run)
        if (cfg["data"]["n_train"], cfg["train"]["seed"]) == (None, 0):
            chosen[(cfg["data"]["kind"], condition_slug(cfg))][report_method(cfg)] = run
            labels[condition_slug(cfg)] = condition(cfg)
    paths = []
    for kind in KIND_LABELS:
        mixed = kind != "sol"
        n_img = count if mixed else 2 * count          # sin croma hay sitio para más ejemplos
        for slug in sorted(labels):
            runs = chosen.get((kind, slug))
            if not runs:
                continue
            cfg, _, op, hodge = load_run(next(iter(runs.values())), device)
            images = None
            if fields is None:
                d = cfg["data"]
                data = CIFARFields(split, kind, d["margin"], d["chroma"], d["grad_fraction"])
                idx = torch.arange(n_img)
                x = data.batch(idx, device)
                sources = [data.images[idx], data.images[data.partner[idx] if kind == "indep" else idx]]
                images = [im.permute(0, 2, 3, 1).numpy() for im in sources]      # de psi y de phi
            else:
                x = fields[kind].to(device)[:n_img]
            y = measure(op, x, cfg["operator"]["noise_std"], torch.Generator(device=x.device).manual_seed(0))
            recs = {"original": x}
            for method in ORDER:
                if methods is not None and method not in methods:
                    continue
                if method == "B0":
                    recs[LABELS[method]] = op.pinv(y)
                elif method == "W":
                    if cfg["operator"]["type"] == "blur":
                        recs[LABELS[method]] = wiener_filter(cfg, op, device, (train_fields or {}).get(kind))(y)
                elif WEIGHTS_FROM.get(method, method) in runs:
                    cfg_m, model, op_m, _ = load_run(runs[WEIGHTS_FROM.get(method, method)], device)
                    trained = cfg_m["method"] if method == PROPOSED else method      # TP se entrena como T2
                    recs[LABELS.get(method, method)] = reconstruct(trained, model, op_m, y)
            tag = "" if len(labels) == 1 else f"_{slug}"
            note = f"{labels[slug]}\n({split}, todas las muestras de entrenamiento, semilla 0)"

            # 1) la imagen de CIFAR-10 y la que se recupera de cada reconstrucción
            pots = {label: hodge.potentials(u)[::-1] for label, u in recs.items()}      # (psi, phi)
            parts = [("luminancia (ψ)", 0)] + ([("croma (φ)", 1)] if mixed else [])
            first = 0 if images is None else 1
            n, rows, cols = len(x), len(parts), len(recs) + first
            fig, axs = plt.subplots(rows * n, cols, figsize=(1.75 * cols, 1.95 * rows * n + 0.8), squeeze=False)
            for r, (part, k) in enumerate(parts):
                truth = pots["original"][k][:, None]
                for j, (label, pot) in enumerate(pots.items()):
                    quality = None if label == "original" else _quality(pot[k][:, None], truth)
                    for i in range(n):
                        ax = axs[rows * i + r, j + first]
                        lo, hi = float(truth[i].min()), float(truth[i].max())
                        ax.imshow(pot[k][i].cpu().numpy(), cmap="gray", vmin=lo, vmax=hi if hi > lo else lo + 1)
                        _clean(ax)
                        ax.set_title(f"{label}\n{'' if quality is None else quality[i]}", fontsize=8)
                for i in range(n):
                    if images is not None:
                        axs[rows * i + r, 0].imshow(images[k][i])
                        _clean(axs[rows * i + r, 0])
                        axs[rows * i + r, 0].set_title("imagen de CIFAR-10\n", fontsize=8)
                    axs[rows * i + r, 0].set_ylabel(f"{i + 1} · {part}", fontsize=8)
            fig.suptitle(f"{KIND_LABELS[kind]}: imagen original e imagen recuperada de cada reconstrucción\n"
                         f"{note}", fontsize=10)
            _save(fig, plt, Path(report) / f"imagenes_{kind}{tag}.png", paths)

            # 2) las dos componentes del campo
            xs, n = x[:count], min(count, len(x))
            fig, axs = plt.subplots(2 * n, len(recs), figsize=(1.75 * len(recs), 3.9 * n + 0.8), squeeze=False)
            for j, (label, u) in enumerate(recs.items()):
                quality = None if label == "original" else _quality(u[:count], xs)
                for i in range(n):
                    lim = float(xs[i].abs().max()) or 1.0
                    for c in range(2):
                        ax = axs[2 * i + c, j]
                        ax.imshow(u[i, c].cpu().numpy(), cmap="RdBu_r", vmin=-lim, vmax=lim)
                        _clean(ax)
                        if j == 0:
                            ax.set_ylabel(f"campo {i + 1} · {'u_x' if c == 0 else 'u_y'}", fontsize=8)
                    axs[2 * i, j].set_title(f"{label}\n{'' if quality is None else quality[i]}", fontsize=8)
            fig.suptitle(f"{KIND_LABELS[kind]}: campo original y reconstrucciones · {note}", fontsize=10)
            _save(fig, plt, Path(report) / f"comparacion_{kind}{tag}.png", paths)

            # 3) el campo visto por su rotacional y su divergencia
            views = [("rotacional", d1)] + ([("divergencia", lambda u: -d0T(u))] if mixed else [])
            for name, fn in views:
                fig, axs = plt.subplots(n, len(recs), figsize=(1.75 * len(recs), 1.95 * n + 0.8), squeeze=False)
                for i in range(n):
                    lim = float(fn(x[i:i + 1]).abs().max()) or 1.0
                    for j, (label, u) in enumerate(recs.items()):
                        axs[i, j].imshow(fn(u[i:i + 1])[0].cpu().numpy(), cmap="RdBu_r", vmin=-lim, vmax=lim)
                        _clean(axs[i, j])
                        if i == 0:
                            axs[i, j].set_title(label, fontsize=9)
                    axs[i, 0].set_ylabel(f"campo {i + 1}", fontsize=8)
                fig.suptitle(f"{KIND_LABELS[kind]}: {name} · {note}", fontsize=10)
                _save(fig, plt, Path(report) / f"ejemplos_{kind}_{name}{tag}.png", paths)
    return paths


def pair_table(rows, pair=MAIN_PAIR, metrics=None):
    """Diferencia pareada por semilla entre los dos métodos de `pair`, en cada métrica de `metrics`,
    y el veredicto por NRMSE: en cuántas semillas gana el primero, el intervalo del 95 % y quién es mejor."""
    name = f"{pair[0]} - {pair[1]}"
    names = tuple(LABELS.get(m, m) for m in pair)
    by_metric = {m: paired_differences(rows, m, (pair,)) for m in (metrics or SUMMARIES)}
    raw = paired_values(rows, "nrmse", (pair,))
    keys = _sorted_keys(next(iter(by_metric.values())))
    if not keys:
        return ""
    lines = ["| Conjunto y condición | Campos | " + " | ".join(HEADERS[m] for m in by_metric)
             + f" | Semillas | {names[0]} gana en | IC 95 % de NRMSE | Veredicto |",
             "|---|---|" + "---|" * (len(by_metric) + 4)]
    for key in keys:
        kind, cond, n = key
        cells = []
        for m, diffs in by_metric.items():
            mean, std, pairs = diffs[key][name]
            cells.append(f"{mean:+.{DIGITS.get(m, 4)}f} ± {std:.{DIGITS.get(m, 4)}f}")
        d = raw[key][name]
        wins, half, text = verdict(d, names)
        center = mean_std(d)[0]
        interval = "—" if math.isinf(half) else f"[{center - half:+.4f}, {center + half:+.4f}]"
        lines.append(f"| {KIND_LABELS[kind]} · {cond} | {n} | " + " | ".join(cells)
                     + f" | {pairs} | {wins} de {len(d)} | {interval} | {text} |")
    return "\n".join(lines) + "\n"


def proposed_tables(rows):
    """Las comparaciones pareadas del TSNR propuesto, con GSNR y con el TSNR de hoy ("" si no hay corridas)."""
    text = ""
    for pair in PROPOSED_PAIRS:
        table = pair_table(rows, pair)
        if table:
            text += f"\n# {pair_title(pair)}\n\n{table}"
    return text


def write_report(out, report, split="test", device="cuda", figures=True, name="tabla", fields=None,
                 train_fields=None, methods=DEFAULT_METHODS):
    """Evalúa todo y escribe la tabla (Markdown y YAML), las curvas y los ejemplos."""
    report = Path(report)
    report.mkdir(parents=True, exist_ok=True)
    rows = [r for r in collect(out, split, device, fields, train_fields) if r["method"] in methods]
    table, diffs = aggregate(rows), paired_differences(rows)
    text = markdown_tables(table, diffs, split) + "".join(
        f"\n# Resumen de {HEADERS[m]}\n\n{summary_table(table, m)}" for m in SUMMARIES)
    versus, proposed = pair_table(rows), proposed_tables(rows)
    if versus:
        text += f"\n# {PAIR_TITLE}\n\n{versus}"
    if versus or proposed:
        text += f"{proposed}\n{PAIR_NOTE}\n"
    (report / f"{name}_{split}.md").write_text(text, encoding="utf-8", newline="\n")
    with open(report / f"{name}_{split}.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(rows, f, sort_keys=False, allow_unicode=True)
    paths = (plot_curves(out, report, methods=methods)
             + plot_examples(out, report, split, device, fields=fields, train_fields=train_fields,
                             methods=methods)) if figures else []
    return table, diffs, [report / f"{name}_{split}.md", *paths], versus


def format_row(name, m):
    return f"{name:<4}" + "".join(f"{m[k]:>12.4f}" for k in SHOWN) + f"{m['n_params']:>12}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluación final de la comparación TSNR.")
    parser.add_argument("--out", type=str, default=str(ROOT / "results" / "runs"), help="Carpeta de corridas")
    parser.add_argument("--report", type=str, default=str(ROOT / "docs" / "resultados"), help="Carpeta del informe")
    parser.add_argument("--name", type=str, default="tabla", help="Nombre base de la tabla")
    parser.add_argument("--run", type=str, default=None, help="Evalúa solo esta corrida, por pantalla")
    parser.add_argument("--method", type=str, default=None, help="Con --run: método (por defecto, el de la corrida)")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--no_figures", action="store_true")
    parser.add_argument("--methods", nargs="*", default=list(DEFAULT_METHODS), metavar="MÉTODO",
                        help=f"Métodos del informe ({' '.join(ORDER)}), o `all`; por defecto, "
                             f"{' '.join(DEFAULT_METHODS)}: GSNR, TSNR, el TSNR propuesto (TP: las corridas de "
                             f"configs/TP.yaml) y las referencias sin red")
    args = parser.parse_args()
    assert set(SHOWN) <= set(NAMES)
    if args.run:
        m = evaluate_run(args.run, args.split, args.method, args.device)
        print(f"{'':<4}" + "".join(f"{k:>12}" for k in SHOWN) + f"{'parámetros':>12}")
        print(format_row(args.method or Path(args.run).name.split("_")[0], m))
    else:
        chosen = ORDER if "all" in args.methods else tuple(args.methods)
        if set(chosen) - set(ORDER):
            parser.error(f"métodos desconocidos: {sorted(set(chosen) - set(ORDER))}; opciones: {' '.join(ORDER)}, all")
        table, _, files, versus = write_report(args.out, args.report, args.split, args.device, not args.no_figures,
                                               args.name, methods=chosen)
        for m in SUMMARIES:
            better = "menos es mejor" if m == "nrmse" else "más es mejor"
            print(f"===== {HEADERS[m]} ({better}) =====\n\n{summary_table(table, m)}")
        if versus:
            print(f"===== {PAIR_TITLE} =====\n\n{versus}\n{PAIR_NOTE}\n")
        # las métricas ya están guardadas en cada corrida: esto solo las vuelve a leer
        rows = [r for r in collect(args.out, args.split, args.device) if r["method"] in chosen]
        for pair in PROPOSED_PAIRS:
            extra = pair_table(rows, pair)
            if extra:
                print(f"===== {pair_title(pair)} =====\n\n{extra}")
        print("archivos:\n  " + "\n  ".join(str(f) for f in files))

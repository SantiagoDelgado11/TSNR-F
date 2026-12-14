"""Reconstrucción iterativa sobre CelebA: GSNR y TSNR dentro del plug-and-play de GSNR.

`eval_images.py` evalúa cada método en un solo paso (la ec. 2). El GSNR del
artículo no se usa así: la predicción de su red es un término de un algoritmo
iterativo con un denoiser (PnP-PGD, 800 iteraciones; `pnp_gnpn_deblur.py`).
Este script pone a GSNR y a TSNR dentro de ese mismo algoritmo (`tsnr/pnp/`),
con los modelos ya entrenados y sin reentrenar nada:

    u       = x_k - tau [ A^T (A x_k - y) + gamma (Q x_k - n) ] - gamma_g L P_N L x_k / |...|
    x_{k+1} = D(u),          x_0 = el método en un paso = A^+ y + n

    n   lo que la red predice del espacio nulo (una sola pasada de red, antes de iterar)
    Q   dónde vive esa predicción: S^T S en GSNR, P_N en TSNR
    D   DnCNN de deepinv, pesos «lipschitz», promediado sobre giros y reflejos

Lo único que cambia entre los dos métodos es el término de la red: el mismo
denoiser, el mismo paso, los mismos gamma y las mismas medidas.

Los parámetros por defecto son los del script de desenfoque de GSNR (alpha =
1.5, gamma = 0.1, gamma_g = 0.1, 800 iteraciones, DnCNN) y se usan en todas las
tareas. tau = alpha / |A^T A|, y gamma se da sobre el operador normalizado
(|A| = 1, que es el caso del desenfoque, el mosaico y Hadamard): el término de
la red avanza alpha * gamma por iteración en cualquier tarea. Sin eso, en la
super-resolución por promedio (|A^T A| = 1/16, tau = 24) el mismo gamma haría
diverger la iteración; GSNR usa allí otro script, con otros valores y otro
denoiser (DRUNet), que aquí no se reproduce.

Por tarea salen:

    A⁺y              sin red y sin iterar
    PnP (sin red)    el algoritmo sin el término de la red ni el de grafo, desde A⁺y: la referencia
    <método>         el método en un paso (el x_0 de la fila siguiente), sobre las mismas imágenes
    <método> + PnP   el método dentro del algoritmo

Cada iteración evalúa el denoiser 8 veces, así que no se recorre todo el test:
se usan sus primeras `--images` imágenes (100 por defecto; GSNR enseña una). Las
medidas y su ruido son los de `eval_images.py` para esas mismas imágenes.

En cada corrida quedan `pnp_<split>.yaml` (métricas, curva de PSNR por iteración
y segundos por imagen) y `pnp_examples_<split>.pt`; se reutilizan mientras no
cambien los parámetros. El informe va a `docs/resultados/celeba/`: la tabla
(`pnp_<split>.md`), y por tarea la curva de PSNR frente a la iteración y la
comparativa visual.

Uso:
    python pnp_images.py                                   # GSNR y TSNR de results/celeba, 100 imágenes de test
    python pnp_images.py --images 32 --iters 400           # más corto
    python pnp_images.py --run results/celeba/<corrida>    # solo esas corridas
    python pnp_images.py --gamma-graph 0                   # sin el regularizador de grafo
    python pnp_images.py --weights-file dncnn.pth          # pesos del denoiser desde un archivo (sin conexión)
"""
import argparse
import time
from collections import defaultdict
from pathlib import Path

import torch
import yaml
from tqdm import tqdm

import eval_images as ei
import train as tr
from few_data import COLORS, GRID, INK, MUTED, REFERENCE_COLOR
from tsnr.metrics import IMAGE_RANGE, MetricMeter, image_metrics, psnr
from tsnr.pnp.denoiser import WEIGHTS, build_denoiser
from tsnr.pnp.pgd import operator_norm, pnp_pgd

METHODS = ("G", "T2")                                    # la comparación: GSNR y TSNR
SUPPORTED = ("G", "T2", "B1")                            # GSNR-Chebyshev no: su filtro no es un proyector
IMAGES, ITERS, ALPHA, GAMMA, GAMMA_GRAPH = 100, 800, 1.5, 0.1, 0.1      # los de `pnp_gnpn_deblur.py`, salvo IMAGES
BATCH = 32
MEASURE_BATCH = 100                                      # el lote de `train.evaluate`: mismo ruido que eval_images.py
PLAIN, PNP = "PnP (sin red)", " + PnP"
ITERATIVE = ("plain", "iterative")                       # filas que salen del algoritmo: tienen curva y tiempo
COLUMNS = ("psnr", "ssim", "rmse", "rmse_range", "rmse_null", "residual")


def make_settings(images=IMAGES, iters=ITERS, alpha=ALPHA, gamma=GAMMA, gamma_graph=GAMMA_GRAPH,
                  weights="lipschitz", equivariant=True, denoiser=None):
    """Parámetros de los que depende el resultado; con otros, lo guardado en una corrida se recalcula.

    denoiser : nombre de un denoiser propio (tests); por defecto, el DnCNN de `weights`.
    """
    name = denoiser or f"dncnn-{weights}" + ("-d4" if equivariant else "")
    return {"images": int(images), "iters": int(iters), "alpha": float(alpha), "gamma": float(gamma),
            "gamma_graph": float(gamma_graph), "denoiser": name}


def learned_term(cfg, model, op, y):
    """-> (x_0, Q, n): el método en un paso, y el proyector y la predicción de su término en el algoritmo.

    n = x_0 - A^+ y es lo que la red pone en el espacio nulo; Q n = n en los dos casos.
    """
    if cfg["method"] not in SUPPORTED:
        raise ValueError(f"el método {cfg['method']} no tiene término en el algoritmo iterativo (opciones: {SUPPORTED})")
    x0 = model(y)
    return x0, (model.S.project if cfg["method"] == "G" else op.null_proj), x0 - op.pinv(y)


def _clock(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


@torch.no_grad()
def reconstruct(loaded, x, s, denoiser, device="cuda", batch=BATCH, examples=0, plain=None):
    """Las primeras `s["images"]` imágenes de `x` con A⁺y, el método en un paso y los dos algoritmos.

    loaded : resultado de `eval_images.load_run`.
    plain  : resultado anterior de la misma tarea; su PnP sin red se copia en vez de repetirse
             (no depende de la corrida: mismas medidas, mismo denoiser).
    -> {"settings", "rows": {fila: métricas}, "curves": {fila: PSNR medio por iteración, de 0 a iters},
        "examples": tensores en CPU de las primeras `examples` imágenes}
    Filas: "pinv", "plain", "one_step", "iterative"; las dos del algoritmo llevan además `seconds`
    (segundos por imagen, sin contar la pasada de red).
    """
    cfg, model, op, hodge = loaded
    device, n, iters = tr.pick_device(device), s["images"], s["iters"]
    if len(x) < n:
        raise ValueError(f"se piden {n} imágenes y la partición solo tiene {len(x)}")
    scale = operator_norm(op, x.shape[1:], device=device)
    step, gamma = s["alpha"] / scale, s["gamma"] * scale     # gamma sobre el operador normalizado: tau gamma = alpha gamma
    gen = torch.Generator(device=device).manual_seed(0)
    todo = ("iterative",) if plain is not None else ITERATIVE
    meters = {k: MetricMeter() for k in ("pinv", "one_step", *todo)}
    curves = {k: torch.zeros(iters + 1, dtype=torch.float64) for k in todo}
    seconds, shown = dict.fromkeys(todo, 0.0), defaultdict(list)
    batches = sum(-(-min(MEASURE_BATCH, n - start) // batch) for start in range(0, n, MEASURE_BATCH))
    bar = tqdm(total=len(todo) * iters * batches, desc=ei.LABELS.get(cfg["method"], cfg["method"]) + PNP,
               unit="it", dynamic_ncols=True, disable=None)
    for start in range(0, n, MEASURE_BATCH):
        chunk = tr.as_signal(x[start:start + MEASURE_BATCH].to(device))
        measured = tr.measure(op, chunk, cfg["operator"]["noise_std"], gen)       # el lote entero, como eval_images.py
        for b in range(0, min(len(chunk), n - start), batch):
            stop = min(b + batch, n - start)
            xb, y = chunk[b:stop], measured[b:stop]
            x0, project, target = learned_term(cfg, model, op, y)
            out = {"pinv": op.pinv(y), "one_step": x0}
            for name in todo:
                def track(k, xk, name=name):
                    curves[name][k] += float(psnr(xk, xb, IMAGE_RANGE).double().sum())
                    bar.update(1 if k else 0)
                learned = name == "iterative"
                t0 = _clock(device)
                out[name] = pnp_pgd(op, y, x0 if learned else out["pinv"], denoiser, step, iters,
                                    project if learned else None, target if learned else None, gamma,
                                    hodge.laplacian if learned else None, s["gamma_graph"], track)
                seconds[name] += _clock(device) - t0
            for name, x_hat in out.items():
                meters[name].update(image_metrics(op, hodge, x_hat, xb, y))
            if start + b < examples:
                keep = examples - start - b
                for name, value in {"x": xb, "measured": y if y.ndim == 4 else None, **out}.items():
                    if value is not None:
                        shown[name].append(value[:keep].float().cpu())
    bar.close()
    rows = {k: m.mean() for k, m in meters.items()}
    for name in todo:
        rows[name]["seconds"] = seconds[name] / n
    result = {"settings": dict(s), "rows": rows, "curves": {k: [round(float(v) / n, 4) for v in c] for k, c in curves.items()},
              "examples": {k: torch.cat(v) for k, v in shown.items()}}
    if examples:
        result["examples"].setdefault("measured", torch.zeros(0))
    if plain is not None:
        result["rows"]["plain"], result["curves"]["plain"] = plain["rows"]["plain"], plain["curves"]["plain"]
        if examples:
            result["examples"]["plain"] = plain["examples"]["plain"][:examples]
    return result


def stored_files(run, split):
    return Path(run) / f"pnp_{split}.yaml", Path(run) / f"pnp_examples_{split}.pt"


def load_stored(run, s, split="test", examples=0):
    """Lo guardado en la corrida si se calculó con los mismos parámetros y con bastantes ejemplos; si no, None."""
    stored, shown = stored_files(run, split)
    if not stored.exists():
        return None
    with open(stored, encoding="utf-8") as f:
        result = yaml.safe_load(f) or {}
    if result.get("settings") != s:
        return None
    result["examples"] = {}
    if examples:
        if not shown.exists():
            return None
        saved = torch.load(shown, map_location="cpu", weights_only=True)
        if saved["x"].shape[0] < examples:
            return None
        result["examples"] = {k: v[:examples] for k, v in saved.items()}
    return result


def save_stored(run, result, split="test"):
    stored, shown = stored_files(run, split)
    with open(stored, "w", encoding="utf-8") as f:
        yaml.safe_dump({k: v for k, v in result.items() if k != "examples"}, f, sort_keys=False, allow_unicode=True)
    if result["examples"]:
        torch.save(result["examples"], shown)


def collect(out=ei.RUNS, s=None, split="test", device="cuda", fields=None, runs=None, methods=METHODS,
            denoiser=None, weights="lipschitz", equivariant=True, weights_file=None, batch=BATCH,
            examples=ei.EXAMPLES):
    """Reconstruye (lo que no esté guardado) con las corridas de imágenes terminadas de `out`.

    fields   : dict {lado: tensor de imágenes} para no leer CelebA (tests).
    denoiser : función x -> D(x) (tests); por defecto se construye el DnCNN, solo si hace falta.
    -> lista de {run, cfg, summary, result}, con `result` como el de `reconstruct`.
    """
    out, s, done, shared, cache = Path(out), s or make_settings(), [], {}, dict(fields or {})
    wanted = None if runs is None else {Path(r).name for r in runs}
    need = -(-s["images"] // MEASURE_BATCH) * MEASURE_BATCH           # lotes de medida enteros
    for run in sorted(p for p in out.iterdir() if ei.is_image_run(p)) if out.is_dir() else []:
        cfg = tr.read_run_config(run)
        if (wanted is not None and run.name not in wanted) or cfg["method"] not in methods:
            continue
        if cfg["method"] not in SUPPORTED:
            print(f"se salta {run.name}: {ei.LABELS.get(cfg['method'], cfg['method'])} no tiene término en el algoritmo")
            continue
        with open(run / "summary.yaml", encoding="utf-8") as f:
            summary = yaml.safe_load(f)
        label, size = ei.task(cfg), cfg["data"]["size"]
        result = load_stored(run, s, split, examples)
        if result is None:
            device = tr.pick_device(device)
            if denoiser is None:
                denoiser = build_denoiser(weights, equivariant, weights_file, device)
            if cache.get(size) is None:
                key = {"val": "n_val", "test": "n_test"}[split]
                cache[size] = tr.load_fields(tr._merge(cfg, {"data": {key: need}}), split)
            result = reconstruct(ei.load_run(run, device), cache[size], s, denoiser, device, batch, examples,
                                 shared.get(label))
            save_stored(run, result, split)
        shared.setdefault(label, result)                     # su PnP sin red vale para las demás corridas de la tarea
        done.append({"run": run.name, "cfg": cfg, "summary": summary, "result": result})
    return done


def table_rows(done):
    """Filas para `eval_images.aggregate`: las referencias una vez por tarea, y cada corrida en un paso y con PnP."""
    rows, reference_done = [], set()
    for d in done:
        cfg, summary, r = d["cfg"], d["summary"], d["result"]["rows"]
        base = {"task": ei.task(cfg), "size": cfg["data"]["size"]}
        if base["task"] not in reference_done:
            reference_done.add(base["task"])
            for name, key in ((ei.LABELS[ei.REFERENCE], "pinv"), (PLAIN, "plain")):
                rows.append({**base, "variant": name, "method": ei.REFERENCE, "n_train": None, "seed": None,
                             "run": None, "metrics": r[key]})
        for suffix, key in (("", "one_step"), (PNP, "iterative")):
            rows.append({**base, "variant": ei.variant(cfg) + suffix, "method": cfg["method"],
                         "n_train": summary["n_train"], "seed": summary["seed"], "run": d["run"], "metrics": r[key]})
    return rows


def mean_curves(done):
    """-> {(tarea, n_train): [(nombre, método, PSNR medio por iteración entre semillas)]}, con el PnP sin red primero."""
    groups, plain = defaultdict(lambda: defaultdict(list)), {}
    for d in done:
        key = (ei.task(d["cfg"]), d["summary"]["n_train"])
        groups[key][(ei.variant(d["cfg"]) + PNP, d["cfg"]["method"])].append(d["result"]["curves"]["iterative"])
        plain.setdefault(key[0], d["result"]["curves"]["plain"])
    mean = lambda curves: [sum(v) / len(v) for v in zip(*curves)]
    rank = lambda item: (ei.ORDER.index(item[1]) if item[1] in ei.ORDER else len(ei.ORDER), item[0])
    return {key: [(PLAIN, ei.REFERENCE, plain[key[0]])]
            + [(name, method, mean(group[(name, method)])) for name, method in sorted(group, key=rank)]
            for key, group in sorted(groups.items())}


def plot_curves(path, curves, title):
    """PSNR medio frente a la iteración: una línea por método y, discontinua, el PnP sin red.

    Dos paneles con las mismas curvas: todas, y solo las de los métodos (sin la referencia, que
    arranca mucho más abajo y aplasta la diferencia entre ellos). El punto de la iteración 0 es el
    arranque: el método en un paso (o A⁺y, sin red). El eje de iteraciones es lineal hasta 1 y
    logarítmico después: casi todo el cambio ocurre en las primeras.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullLocator
    last = len(curves[0][2]) - 1
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.9))
    spare = iter(["#ee7fac", "#6a4ce2", "#ec4647", "#008a17"])
    colors = {name: REFERENCE_COLOR if method == ei.REFERENCE else COLORS.get(method) or next(spare)
              for name, method, _ in curves}
    panels = (("PSNR (dB)", curves), ("PSNR (dB): solo los métodos", [c for c in curves if c[1] != ei.REFERENCE]))
    for ax, (heading, shown) in zip(axs, panels):
        for name, method, values in shown:
            reference = method == ei.REFERENCE
            ax.plot(range(len(values)), values, color=colors[name], lw=1.4 if reference else 2,
                    ls=(0, (4, 3)) if reference else "-", label=name)
            ax.plot([0], values[:1], ls="", marker="o", ms=7, color=colors[name], mec="white", mew=1.4,
                    clip_on=False, zorder=3)
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xlim(0, last)
        ticks = sorted({t for t in (0, 1, 10, 100, 1000) if t < last} | {last})
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels([str(t) for t in ticks])
        ax.set_xlabel("iteración (0 = punto de partida)", color=MUTED)
        ax.set_title(heading, loc="left", fontsize=10, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#c2c2c2")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=1 if len(curves) > 3 else len(curves),
               frameon=False, fontsize=8.5, labelcolor=INK)
    fig.suptitle(title, fontsize=9.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07 + 0.045 * (len(curves) if len(curves) > 3 else 1), 1, 0.95))
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)
    return path


def comparison_examples(done):
    """-> {(tarea, n_train): {columna: ejemplos para `eval_images.comparison_figure`}}: el PnP sin red y,
    de cada método (su semilla más baja), en un paso y con PnP. Vacío si no se guardaron ejemplos."""
    groups = defaultdict(dict)
    for d in done:
        if d["result"]["examples"]:
            group, entry = groups[(ei.task(d["cfg"]), d["summary"]["n_train"])], (d["summary"]["seed"], d)
            name = (ei.variant(d["cfg"]), d["cfg"]["method"])
            if name not in group or entry[0] < group[name][0]:
                group[name] = entry
    rank = lambda item: (ei.ORDER.index(item[1]) if item[1] in ei.ORDER else len(ei.ORDER), item[0])
    out = {}
    for key, group in sorted(groups.items()):
        column = lambda e, k: {"x": e["x"], "x_hat": e[k], "pinv": e["pinv"], "measured": e["measured"]}
        ordered = sorted(group, key=rank)
        columns = {PLAIN: column(group[ordered[0]][1]["result"]["examples"], "plain")}
        for name in ordered:
            e = group[name][1]["result"]["examples"]
            columns[name[0]], columns[name[0] + PNP] = column(e, "one_step"), column(e, "iterative")
        out[key] = columns
    return out


def _cell(entry, metric, digits):
    if metric not in entry:
        return "—"
    mean, std = entry[metric]
    return f"{mean:.{digits}f}" if entry["n"] < 2 else f"{mean:.{digits}f} ± {std:.{digits}f}"


def markdown(table, s, split, figures=None, curves=None):
    """Tabla por tarea. `figures`: {(tarea, n_train): [(título, archivo)]} para enlazarlas debajo;
    `curves`: resultado de `mean_curves`, para la columna con el máximo de cada curva."""
    lines = [f"# CelebA (k=0): reconstrucción iterativa (plug-and-play) sobre {split}", "",
             f"Las primeras {s['images']} imágenes de la partición, con las medidas y el ruido de `eval_images.py`. "
             "El algoritmo es el PnP-PGD de GSNR (`tsnr/pnp/pgd.py`): "
             f"{s['iters']} iteraciones, paso α = {s['alpha']:g} entre la norma de AᵀA, denoiser `{s['denoiser']}`, "
             f"γ = {s['gamma']:g} para el término de la red (sobre el operador normalizado: avanza αγ por "
             f"iteración) y γ_g = {s['gamma_graph']:g} para el de grafo. Son los valores del script de desenfoque "
             "de GSNR, los mismos en todas las tareas.", "",
             f"- **{ei.LABELS[ei.REFERENCE]}**: sin red y sin iterar.",
             f"- **{PLAIN}**: el algoritmo sin el término de la red ni el de grafo, desde A⁺y. Es la referencia: "
             "lo que da el denoiser solo.",
             "- **GSNR**, **TSNR**: el método en un paso, sobre estas mismas imágenes. Es el punto de partida de "
             "la fila siguiente.",
             f"- **GSNR{PNP}**, **TSNR{PNP}**: el método dentro del algoritmo. La red corre una vez; lo que predice del "
             "espacio nulo entra como un término de cada iteración (sobre SᵀS en GSNR, sobre P_N en TSNR).", "",
             "PSNR y SSIM: más es mejor; en las demás, menos. «Δ PSNR» es lo que gana el método al iterar frente a "
             "sí mismo en un paso. «Máx. de la curva» es el PSNR más alto de la curva media y en qué iteración "
             "cae: se elige mirando la imagen verdadera, así que es un diagnóstico (si queda lejos del valor "
             "final, el algoritmo se pasa de iteraciones), no un resultado. «s/imagen» es el tiempo del algoritmo "
             "en este equipo, sin la pasada de red. "
             "Tras iterar, A x̂ ya no es y (el denoiser también cambia el rango): «residuo» deja de ser cero y "
             "«RMSE rango» puede bajar del ruido de las medidas.", ""]
    for (label, n), methods in table.items():
        lines += [f"## {label} · {n} imágenes de entrenamiento", "",
                  "| Método | Semillas | " + " | ".join(ei.HEADERS[c] for c in COLUMNS)
                  + " | Δ PSNR (dB) | Máx. de la curva (dB) | s/imagen |",
                  "|---|---|" + "---|" * (len(COLUMNS) + 3)]
        peaks = {c[0]: max(enumerate(c[2]), key=lambda item: item[1]) for c in (curves or {}).get((label, n), [])}
        for name, e in methods.items():
            seeds = "—" if e["method"] in ei.NO_NETWORK else str(e["n"])
            base = methods.get(name[:-len(PNP)]) if name.endswith(PNP) else None
            gain = "—" if base is None else f"{e['psnr'][0] - base['psnr'][0]:+.2f}"
            peak = f"{peaks[name][1]:.2f} (it. {peaks[name][0]})" if name in peaks else "—"
            lines.append(f"| {name} | {seeds} | " + " | ".join(_cell(e, c, ei.DIGITS.get(c, 4)) for c in COLUMNS)
                         + f" | {gain} | {peak} | {_cell(e, 'seconds', 2)} |")
        lines.append("")
        for title, path in (figures or {}).get((label, n), []):
            lines += [f"![{title}]({path.name})", ""]
    return "\n".join(lines)


def write_report(out=ei.RUNS, report=ei.REPORT, s=None, split="test", device="cuda", name="pnp", fields=None,
                 runs=None, methods=METHODS, denoiser=None, weights="lipschitz", equivariant=True,
                 weights_file=None, batch=BATCH, examples=ei.EXAMPLES):
    """Reconstruye lo que falte y escribe la tabla (Markdown y YAML) y las figuras. -> (tabla, archivos)."""
    report, s = Path(report), s or make_settings(weights=weights, equivariant=equivariant)
    report.mkdir(parents=True, exist_ok=True)
    done = collect(out, s, split, device, fields, runs, methods, denoiser, weights, equivariant, weights_file,
                   batch, examples)
    rows = table_rows(done)
    table = ei.aggregate(rows)
    figures, shown, curves = defaultdict(list), comparison_examples(done), mean_curves(done)
    for (label, n), lines in curves.items():
        stem, title = f"{ei.slug(label)}_n{n}_{split}", f"{label} · {n} imágenes de entrenamiento · {split}"
        figures[(label, n)].append(("PSNR por iteración", plot_curves(report / f"{name}_curvas_{stem}.png", lines, title)))
        if (label, n) in shown:
            path = ei.comparison_figure(shown[(label, n)], title, report / f"{name}_comparativa_{stem}.png")
            figures[(label, n)].append(("Comparativa visual", path))
    files = [report / f"{name}_{split}.md", report / f"{name}_{split}.yaml"]
    files[0].write_text(markdown(table, s, split, figures, curves), encoding="utf-8", newline="\n")
    with open(files[1], "w", encoding="utf-8") as f:
        yaml.safe_dump({"settings": s, "rows": rows}, f, sort_keys=False, allow_unicode=True)
    return table, files + [path for group in figures.values() for _, path in group]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GSNR y TSNR dentro del algoritmo plug-and-play de GSNR (CelebA).")
    parser.add_argument("--out", type=str, default=str(ei.RUNS), help="Carpeta de corridas")
    parser.add_argument("--report", type=str, default=str(ei.REPORT), help="Carpeta del informe")
    parser.add_argument("--name", type=str, default="pnp", help="Nombre base de la tabla y las figuras")
    parser.add_argument("--run", nargs="*", default=None, help="Solo estas corridas (por defecto, todas las de --out)")
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=SUPPORTED,
                        help="Métodos de las corridas que entran (G = GSNR, T2 = TSNR)")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--images", type=int, default=IMAGES, help="Imágenes de la partición que se reconstruyen")
    parser.add_argument("--batch", type=int, default=BATCH, help="Imágenes que se iteran a la vez")
    parser.add_argument("--iters", type=int, default=ITERS, help="Iteraciones del algoritmo")
    parser.add_argument("--alpha", type=float, default=ALPHA, help="Paso: alpha / |A^T A|")
    parser.add_argument("--gamma", type=float, default=GAMMA, help="Peso del término de la red")
    parser.add_argument("--gamma-graph", type=float, default=GAMMA_GRAPH, help="Paso del regularizador de grafo (0 = sin él)")
    parser.add_argument("--weights", type=str, default="lipschitz", choices=list(WEIGHTS), help="Pesos del DnCNN de deepinv")
    parser.add_argument("--weights-file", type=str, default=None, help="Archivo local con los pesos del DnCNN")
    parser.add_argument("--no-equivariant", action="store_true", help="DnCNN a secas, sin promediar giros y reflejos")
    parser.add_argument("--examples", type=int, default=ei.EXAMPLES, help="Imágenes de la comparativa visual (0 = sin ella)")
    args = parser.parse_args()
    settings = make_settings(args.images, args.iters, args.alpha, args.gamma, args.gamma_graph, args.weights,
                             not args.no_equivariant)
    table, files = write_report(args.out, args.report, settings, args.split, args.device, args.name, runs=args.run,
                                methods=tuple(args.methods), weights=args.weights,
                                equivariant=not args.no_equivariant, weights_file=args.weights_file,
                                batch=args.batch, examples=min(args.examples, args.images))
    if not table:
        print(f"no hay corridas terminadas de {', '.join(args.methods)} en {args.out}")
    else:
        print(files[0].read_text(encoding="utf-8"))
        print("archivos:\n  " + "\n  ".join(str(f) for f in files))

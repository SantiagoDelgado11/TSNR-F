"""Cambio de resolución: entrenar a una resolución y evaluar a otra (64 -> 128).

Los operadores delta y P_N están definidos en cualquier malla y la red es
convolucional, así que un modelo entrenado a 64 x 64 se puede aplicar tal cual
a 128 x 128: se reconstruye el operador de medida al tamaño nuevo y se cargan
los mismos pesos (docs/TSNR_como_subir_rendimiento.md, §5). Para cada corrida
la tabla da:

    nativa      el modelo en la resolución en la que se entrenó
    desplazada  el mismo modelo en la resolución nueva
    A⁺y         la referencia sin red en la resolución nueva
    (opcional)  una corrida entrenada directamente en la resolución nueva (--native)

Qué se puede desplazar: todo lo que no guarde matrices del tamaño de la imagen.
La S densa de GSNR son autovectores de una matriz HW x HW: no se traslada, hay
que volver a calcularla, y a 128 x 128 ya no cabe. Esas corridas salen en la
tabla como «no aplicable», que es justo el argumento a favor de la versión sin
matrices (GSNR-Chebyshev, §8).

Qué significa el desplazamiento según la tarea: en super-resolución y
demosaicing el operador es el mismo patrón a otra escala; en el desenfoque el
núcleo se mide en píxeles (sigma_k = 1 es un desenfoque relativamente más
suave a 128 que a 64), y en Hadamard las primeras m filas de H_n no son las
mismas funciones a otro n. En esos dos casos el desplazamiento cambia también
el problema, no solo la malla.

Uso:
    python resolution_shift.py --run results/celeba/<corrida a 128> --size 256
    python resolution_shift.py --run <a> <b> --size 256 --native results/celeba/<corrida a 256>
"""
import argparse
from pathlib import Path

import yaml

import eval_images as ei
import train as tr

COLUMNS = ("psnr", "ssim", "rmse", "nrmse", "rmse_range", "rmse_null", "null_c", "null_h")


def shifted_images(cfg, size, split):
    return tr.load_fields(tr._merge(cfg, {"data": {"size": size}}), split)


def shift_rows(runs, size, split="test", device="cuda", fields=None, native=()):
    """-> filas {run, variant, task, where, size, metrics | error}.

    fields: dict {lado: tensor de imágenes} para no leer CelebA (tests).
    """
    cache, rows, reference_done = dict(fields or {}), [], set()

    def images(cfg, n):
        if n not in cache:
            cache[n] = shifted_images(cfg, n, split)
        return cache[n]

    for run in runs:
        cfg = tr.read_run_config(run)
        if not tr.is_image(cfg):
            raise ValueError(f"{run} no es una corrida sobre imágenes")
        trained = cfg["data"]["size"]
        row = {"run": Path(run).name, "variant": ei.variant(cfg), "task": ei.task(cfg)}
        rows.append({**row, "where": "nativa", "size": trained,
                     "metrics": ei.evaluate_run(run, split, None, device, images(cfg, trained))})
        try:
            metrics = ei.evaluate_run(run, split, None, device, images(cfg, size), size=size)
            rows.append({**row, "where": "desplazada", "size": size, "metrics": metrics})
        except ValueError as error:
            if cfg["method"] != "G":                      # solo la S densa deja de existir a otro tamaño
                raise
            rows.append({**row, "where": "desplazada", "size": size, "error": str(error)})
        key = ei.task(tr._merge(cfg, {"data": {"size": size}}))
        if key not in reference_done:                     # A^+ y a la resolución nueva, una vez por tarea
            reference_done.add(key)
            shifted = tr._merge(cfg, {"data": {"size": size}, "method": "B1"})
            op, hodge, _ = tr.build_operator(shifted, tr.pick_device(device))
            metrics = tr.evaluate("B0", None, op, hodge, images(cfg, size), cfg["operator"]["noise_std"],
                                  device=tr.pick_device(device))
            rows.append({"run": None, "variant": ei.LABELS["B0"], "task": key, "where": "sin red", "size": size,
                         "metrics": metrics})
    for run in native:
        cfg = tr.read_run_config(run)
        rows.append({"run": Path(run).name, "variant": ei.variant(cfg), "task": ei.task(cfg),
                     "where": "entrenada a esta resolución", "size": cfg["data"]["size"],
                     "metrics": ei.evaluate_run(run, split, None, device, images(cfg, cfg["data"]["size"]))})
    return rows


def markdown(rows, size, split, columns=COLUMNS):
    lines = [f"# Cambio de resolución: evaluación a {size} × {size} sobre {split}", "",
             "Cada modelo se evalúa en la resolución en la que se entrenó («nativa») y, con los mismos pesos y "
             f"el operador reconstruido, a {size} × {size} («desplazada»). `A⁺y` es la referencia sin red en la "
             "resolución nueva. PSNR y SSIM: más es mejor; en las demás, menos. Columnas como en "
             "`eval_images.py`.", "",
             "| Método | Corrida | Evaluación | Lado | " + " | ".join(ei.HEADERS[c] for c in columns) + " |",
             "|---|---|---|---|" + "---|" * len(columns)]
    for r in rows:
        head = f"| {r['variant']} | {r['run'] or '—'} | {r['where']} | {r['size']} | "
        if "error" in r:
            lines.append(head + "no aplicable | " + " | ".join("—" for _ in columns[1:]) + " |")
        else:
            lines.append(head + " | ".join(f"{r['metrics'][c]:.{ei.DIGITS.get(c, 4)}f}" for c in columns) + " |")
    notes = sorted({r["error"] for r in rows if "error" in r})
    if notes:
        lines += ["", "No aplicable:"] + [f"- {n}" for n in notes]
    return "\n".join(lines) + "\n"


def write_shift(runs, size, report=ei.REPORT, split="test", device="cuda", fields=None, native=(), name=None):
    report = Path(report)
    report.mkdir(parents=True, exist_ok=True)
    rows = shift_rows(runs, size, split, device, fields, native)
    base = report / (name or f"cambio_resolucion_{size}_{split}")
    files = [base.with_suffix(".md"), base.with_suffix(".yaml")]
    files[0].write_text(markdown(rows, size, split), encoding="utf-8", newline="\n")
    with open(files[1], "w", encoding="utf-8") as f:
        yaml.safe_dump(rows, f, sort_keys=False, allow_unicode=True)
    return rows, files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evalúa corridas de CelebA a otra resolución que la de entrenamiento.")
    parser.add_argument("--run", nargs="+", required=True, help="Corridas entrenadas (p. ej. a 64 x 64)")
    parser.add_argument("--size", type=int, default=128, help="Lado de la resolución de evaluación")
    parser.add_argument("--native", nargs="*", default=[], help="Corridas entrenadas ya a esa resolución, de referencia")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--report", type=str, default=str(ei.REPORT))
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()
    rows, files = write_shift(args.run, args.size, args.report, args.split, args.device, native=args.native)
    print(markdown(rows, args.size, args.split))
    print("archivos:\n  " + "\n  ".join(str(f) for f in files))

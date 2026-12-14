"""Curva de pocos datos sobre CelebA: error frente al nº de imágenes de entrenamiento.

Es el régimen en el que el sesgo inductivo debería contar
(docs/TSNR_como_subir_rendimiento.md, §5): con datos de sobra todos los métodos
con las mismas salidas posibles convergen al mismo estimador. Entrena cada
método con n_train en {500, 1 000, 2 000, 5 000, 10 000} (subconjuntos
anidados de las mismas 10 000 imágenes: cada uno contiene al anterior) y
evalúa el mejor modelo por validación sobre el test oficial.

Presupuesto: por defecto todas las corridas dan los mismos pasos, los de las
50 épocas del conjunto mayor, para que la curva mida el efecto de los datos y
no el de entrenar menos (el modelo se elige por validación, así que
sobreajustar los conjuntos pequeños no se premia). Con `--by-epochs` cada una
da sus 50 épocas, como haría GSNR.

Cada corrida es un proceso `train.py --resume`: se puede repetir el comando
hasta completar la curva. Salidas en la carpeta del informe:

    pocos_datos_<tarea>.md / .yaml   tabla con todas las métricas por tamaño
    pocos_datos_<tarea>.png          PSNR y error en el espacio nulo frente a n_train

Con k=0 no se espera que TSNR se separe de GSNR (§0.1): aquí la curva es un
banco de pruebas del protocolo, que es el mismo que se usará con k=1.

Uso:
    python few_data.py --config configs/celeba/sr4_128.yaml --methods T2 GC
    python few_data.py --config configs/celeba/cs_128.yaml --methods T2 G --seeds 0 1 2 --set gsnr.max_pixels=16384
    python few_data.py --config configs/celeba/cs_128.yaml --dry          # solo lista las corridas
"""
import argparse
import subprocess
import sys
from pathlib import Path

import yaml

import eval_images as ei
import train as tr

SIZES = (500, 1000, 2000, 5000, 10000)
DEFAULT_METHODS = ("G", "T2")
PANELS = (("psnr", "PSNR (dB)"), ("rmse_null", "RMSE en el espacio nulo"))
# Un color por método (no por posición): el orden fijo de la paleta de referencia
COLORS = {"G": "#257de0", "GC": "#f47230", "T2": "#00b894", "B1": "#f2a600"}
REFERENCE_COLOR, INK, MUTED, GRID = "#666666", "#191919", "#666666", "#e7e7e7"


def budget_overrides(config, sizes, extra=()):
    """Sustituciones para que todas las corridas den los pasos del conjunto mayor."""
    cfg = tr.load_config(config, list(extra))
    total, every = tr.budget(cfg, max(sizes))
    return ["train.epochs=null", "train.eval_epochs=null", f"train.steps={total}", f"train.eval_every={every}"]


def jobs(config, methods=DEFAULT_METHODS, sizes=SIZES, seeds=(0,), extra=(), by_epochs=False):
    """-> lista de sustituciones, una por corrida, ordenadas por semilla y tamaño."""
    fixed = list(extra) + ([] if by_epochs else budget_overrides(config, sizes, extra))
    return [[f"method={m}", f"data.n_train={n}", f"train.seed={seed}", *fixed]
            for seed in seeds for n in sizes for m in methods]


def run_names(config, all_jobs):
    return [tr.run_name(tr.load_config(config, job)) for job in all_jobs]


def pending(config, all_jobs):
    return [job for job in all_jobs if not (tr.run_dir(tr.load_config(config, job)) / "summary.yaml").exists()]


def launch(config, job):
    cmd = [sys.executable, "-X", "utf8", str(tr.ROOT / "train.py"), "--config", str(config), "--resume",
           "--set", *job]
    return subprocess.run(cmd, cwd=tr.ROOT).returncode


def curve(rows, metric):
    """-> {variante: [(n_train, media, desviación)]} y {variante: valor} de las referencias sin red."""
    table = ei.aggregate(rows)
    lines, reference = {}, {}
    for (_, n), methods in sorted(table.items(), key=lambda kv: kv[0][1]):
        for name, e in methods.items():
            if e["method"] in ei.NO_NETWORK:                 # A⁺y y los techos: líneas horizontales
                reference[name] = e[metric][0]
            else:
                lines.setdefault((e["method"], name), []).append((n, *e[metric]))
    return lines, reference


def plot(path, rows, title):
    """PSNR y error en el espacio nulo frente al nº de imágenes de entrenamiento."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, len(PANELS), figsize=(5.2 * len(PANELS), 3.8))
    for ax, (metric, label) in zip(axs, PANELS):
        lines, reference = curve(rows, metric)
        spare = iter(["#ee7fac", "#008a17", "#6a4ce2", "#ec4647"])
        used = set()
        for (method, name), points in lines.items():
            color = COLORS.get(method) if method not in used else None
            used.add(method)
            color = color or next(spare)
            n, mean, std = zip(*points)
            ax.plot(n, mean, color=color, lw=2, marker="o", ms=6, mec="white", mew=1.2, label=name)
            if any(s > 0 for s in std):
                ax.fill_between(n, [m - s for m, s in zip(mean, std)], [m + s for m, s in zip(mean, std)],
                                color=color, alpha=0.15, lw=0)
        dashes = [(0, (4, 3)), (0, (1, 2)), (0, (7, 2, 1, 2))]             # una forma de trazo por referencia
        for i, (name, value) in enumerate(reference.items()):
            ax.axhline(value, color=REFERENCE_COLOR, lw=1.2, ls=dashes[i % len(dashes)], label=f"{name} (sin red)")
        sizes = sorted({p[0] for points in lines.values() for p in points})
        ax.set_xscale("log")
        ax.set_xticks(sizes)
        ax.set_xticklabels([f"{s:,}".replace(",", " ") for s in sizes])
        ax.minorticks_off()
        ax.set_xlabel("imágenes de entrenamiento", color=MUTED)
        ax.set_title(label, loc="left", fontsize=10, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#c2c2c2")
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(4, len(labels)), frameon=False, fontsize=9,
               labelcolor=INK)
    fig.suptitle(title, fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.09, 1, 0.95))
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)


def slug(config):
    return Path(config).stem


def write_curve(config, all_jobs, report=ei.REPORT, split="test", device="cuda", fields=None, out=None):
    """Evalúa las corridas de `all_jobs` y escribe la tabla y la figura. -> (filas, archivos)."""
    report = Path(report)
    report.mkdir(parents=True, exist_ok=True)
    cfg = tr.load_config(config, all_jobs[0])
    out = Path(out or cfg["out"])
    rows = ei.collect(out, split, device, fields, runs=run_names(config, all_jobs))
    table = ei.aggregate(rows)
    base = report / f"pocos_datos_{slug(config)}"
    files = [base.with_suffix(".md"), base.with_suffix(".yaml")]
    files[0].write_text(ei.markdown(table, split), encoding="utf-8", newline="\n")
    with open(files[1], "w", encoding="utf-8") as f:
        yaml.safe_dump(rows, f, sort_keys=False, allow_unicode=True)
    if any(r["method"] not in ei.NO_NETWORK for r in rows):
        plot(base.with_suffix(".png"), rows, f"Curva de pocos datos · {ei.task(cfg)} · {split}")
        files.append(base.with_suffix(".png"))
    return rows, files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Curva de pocos datos sobre CelebA.")
    parser.add_argument("--config", type=str, required=True, help="YAML de la tarea, p. ej. configs/celeba/sr4_128.yaml")
    parser.add_argument("--methods", nargs="+", default=list(DEFAULT_METHODS), metavar="MÉTODO",
                        help="T2 (TSNR), G (GSNR, S densa; a 128 x 128 pide gsnr.max_pixels=16384), GC (GSNR-Chebyshev), B1")
    parser.add_argument("--sizes", nargs="+", type=int, default=list(SIZES), metavar="N")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0], metavar="SEMILLA")
    parser.add_argument("--set", nargs="*", default=[], metavar="CLAVE=VALOR", dest="extra",
                        help="Sustituciones añadidas a todas las corridas")
    parser.add_argument("--by-epochs", action="store_true",
                        help="Cada corrida da sus épocas (menos pasos con menos datos), como GSNR")
    parser.add_argument("--report", type=str, default=str(ei.REPORT))
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dry", action="store_true", help="Solo lista las corridas pendientes")
    parser.add_argument("--no-train", action="store_true", help="No entrena: evalúa las corridas que ya existan")
    args = parser.parse_args()
    all_jobs = jobs(args.config, args.methods, args.sizes, args.seeds, args.extra, args.by_epochs)
    todo = pending(args.config, all_jobs)
    print(f"{len(all_jobs)} corridas en la curva, {len(all_jobs) - len(todo)} ya terminadas", flush=True)
    if args.dry:
        for name in run_names(args.config, todo):
            print(name)
        sys.exit(0)
    failed = []
    if not args.no_train:
        for k, job in enumerate(todo, 1):
            print(f"[{k}/{len(todo)}] {' '.join(job[:3])}", flush=True)
            if launch(args.config, job):
                failed.append(job)
    rows, files = write_curve(args.config, all_jobs, args.report, args.split, args.device)
    print(ei.markdown(ei.aggregate(rows), args.split))
    print("archivos:\n  " + "\n  ".join(str(f) for f in files))
    if failed:
        print(f"{len(failed)} corridas fallaron:\n  " + "\n  ".join(" ".join(j[:3]) for j in failed))
        sys.exit(1)

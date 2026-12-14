"""Entrenamiento completo de CelebA a 128 x 128, GSNR frente a TSNR, en un solo comando.

Entrena, una detrás de otra y enseñando el progreso de cada una, las corridas
del plan: cuatro tareas (super-resolución x4, demosaicing, compressed sensing y
desenfoque), dos métodos (GSNR con su S entera y TSNR) y tres semillas, 24 en
total. Cuando están todas, evalúa: la tabla con un paso (`eval_images.py`) y la
del esquema iterativo de 800 pasos (`pnp_images.py`).

    python entrenar_celeba.py                  # las 24 corridas y la evaluación
    python entrenar_celeba.py --runs 8         # solo las 8 primeras: una semilla completa
    python entrenar_celeba.py --runs 2         # una prueba: super-resolución, GSNR y TSNR
    python entrenar_celeba.py --dry            # enseña el plan y lo que falta, sin entrenar
    python entrenar_celeba.py --methods tsnr_f # TSNR-F con el mismo plan: cuatro tareas por tres semillas

Las corridas van por semilla: las 8 primeras son la comparación completa con la
semilla 0, las 8 siguientes con la 1 y las 8 últimas con la 2. El comando se
puede repetir: las corridas terminadas se saltan y la interrumpida continúa
donde iba, así que `--runs 8` y después `--runs 24` solo entrena las 16 nuevas.

Las corridas quedan en `results/celeba128/` y los informes en
`docs/resultados/celeba128/`.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import train as tr

ROOT = Path(__file__).resolve().parent
TASKS = {"sr4_128": "super-resolución ×4", "demosaic_128": "demosaicing", "cs_128": "compressed sensing 20 %",
         "blur_128": "desenfoque"}
METHODS = {"G": "GSNR", "T2": "TSNR"}
OPTIONAL = {"tsnr_f": "TSNR-F"}                           # no están en el plan por defecto: se piden con --methods
SEEDS = (0, 1, 2)
OUT = ROOT / "results" / "celeba128"
REPORT = ROOT / "docs" / "resultados" / "celeba128"


def plan(seeds=SEEDS, tasks=tuple(TASKS), methods=tuple(METHODS)):
    """-> lista de (semilla, tarea, método), por semilla: cada 8 corridas, una comparación completa."""
    return [(s, t, m) for s in seeds for t in tasks for m in methods]


def overrides(job, out, extra=()):
    seed, _, method = job
    return [f"method={method}", f"train.seed={seed}", f"out={Path(out).as_posix()}", *extra]


def run_folder(job, out, extra=()):
    cfg = tr.load_config(tr.CONFIGS / "celeba" / f"{job[1]}.yaml", overrides(job, out, extra))
    return tr.run_dir(cfg)


def finished(job, out, extra=()):
    return (run_folder(job, out, extra) / "summary.yaml").exists()


def label(job):
    seed, task, method = job
    return f"{TASKS[task]} · {(METHODS | OPTIONAL)[method]} · semilla {seed}"


def train_command(job, out, extra=()):
    return [sys.executable, "-X", "utf8", str(ROOT / "train.py"), "--config",
            str(tr.CONFIGS / "celeba" / f"{job[1]}.yaml"), "--resume", "--set", *overrides(job, out, extra)]


def eval_commands(out, report, iters=None, images=None):
    """Las dos evaluaciones: con un paso y con el esquema iterativo."""
    where = ["--out", str(out), "--report", str(report)]
    pnp = [sys.executable, "-X", "utf8", str(ROOT / "pnp_images.py"), *where]
    if iters is not None:
        pnp += ["--iters", str(iters)]
    if images is not None:
        pnp += ["--images", str(images)]
    return [("Evaluación con un paso: GSNR frente a TSNR", [sys.executable, "-X", "utf8", str(ROOT / "eval_images.py"), *where]),
            ("Evaluación con el esquema iterativo", pnp)]


def status(jobs, out, extra=()):
    """Texto con el estado de cada corrida del plan y el recuento."""
    done = [finished(job, out, extra) for job in jobs]
    lines = [f"  {i:>2}. {'hecha    ' if ok else 'pendiente'}  {label(job)}" for i, (job, ok) in enumerate(zip(jobs, done), 1)]
    return "\n".join(lines) + f"\nTerminadas: {sum(done)} de {len(jobs)}", sum(done)


def minutes(seconds):
    return f"{seconds / 60:.0f} min" if seconds < 5400 else f"{seconds / 3600:.1f} h"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Entrenamiento completo de CelebA a 128 x 128: GSNR frente a TSNR.")
    parser.add_argument("--runs", type=int, default=None, metavar="N",
                        help="Número de corridas: solo las N primeras del plan (por defecto, todas: 24). "
                             "8 = la semilla 0 completa, 16 = dos semillas")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS), metavar="SEMILLA", help="Semillas (por defecto 0 1 2)")
    parser.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS), metavar="TAREA",
                        help=f"Tareas (por defecto, todas: {' '.join(TASKS)})")
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=[*METHODS, *OPTIONAL], metavar="MÉTODO",
                        help="Métodos: G (GSNR) y T2 (TSNR), por defecto los dos; tsnr_f (TSNR-F) solo si se pide")
    parser.add_argument("--out", type=str, default=str(OUT), help="Carpeta de las corridas")
    parser.add_argument("--report", type=str, default=str(REPORT), help="Carpeta de los informes")
    parser.add_argument("--dry", action="store_true", help="Solo enseña el plan y lo que falta")
    parser.add_argument("--no-eval", action="store_true", help="Entrena y no evalúa")
    parser.add_argument("--iters", type=int, default=None, help="Pasos del esquema iterativo (por defecto, los 800 de pnp_images.py)")
    parser.add_argument("--images", type=int, default=None, help="Imágenes de test del esquema iterativo (por defecto, 100)")
    parser.add_argument("--set", nargs="*", default=[], metavar="CLAVE=VALOR", dest="extra",
                        help="Sustituciones para todas las corridas, por ejemplo train.epochs=5")
    args = parser.parse_args(argv)
    if len(set(args.seeds)) != len(args.seeds):
        parser.error(f"semillas repetidas: {args.seeds}")
    jobs = plan(args.seeds, args.tasks, args.methods)
    if args.runs is not None:
        if not 1 <= args.runs <= len(jobs):
            parser.error(f"--runs debe estar entre 1 y {len(jobs)} (las corridas del plan): {args.runs}")
        jobs = jobs[:args.runs]

    text, done = status(jobs, args.out, args.extra)
    print(f"Plan: {len(jobs)} corridas en {args.out}\n{text}", flush=True)
    if args.dry:
        return 0

    start, trained = time.time(), []
    for i, job in enumerate(jobs, 1):
        print(f"\n===== Corrida {i} de {len(jobs)}: {label(job)} =====", flush=True)
        if finished(job, args.out, args.extra):
            print("ya terminada, se salta", flush=True)
            continue
        t0 = time.time()
        try:
            code = subprocess.run(train_command(job, args.out, args.extra), cwd=ROOT).returncode
        except KeyboardInterrupt:
            print("\nInterrumpido. Repite el mismo comando para continuar donde iba.", flush=True)
            return 130
        if code != 0:
            print(f"\nLa corrida {i} ha fallado (el error está justo encima). Las anteriores están guardadas; "
                  f"al repetir el comando se continúa desde esta.\n{status(jobs, args.out, args.extra)[0]}", flush=True)
            return 1
        trained.append(time.time() - t0)
        left = sum(not finished(j, args.out, args.extra) for j in jobs[i:])
        print(f"corrida {i} de {len(jobs)} hecha en {minutes(trained[-1])}"
              + (f"; quedan {left}, unos {minutes(left * sum(trained) / len(trained))}" if left else ""), flush=True)

    text, done = status(jobs, args.out, args.extra)
    print(f"\n===== Entrenamiento completo =====\n{text}\nTiempo de esta sesión: {minutes(time.time() - start)}", flush=True)
    if args.no_eval:
        return 0
    for title, command in eval_commands(args.out, args.report, args.iters, args.images):
        print(f"\n===== {title} =====", flush=True)
        if subprocess.run(command, cwd=ROOT).returncode != 0:
            print("\nLa evaluación ha fallado (el error está justo encima). El entrenamiento está completo y guardado: "
                  "al repetir el comando solo se vuelve a evaluar.", flush=True)
            return 1
    print(f"\nListo. Informes en {args.report}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

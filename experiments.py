"""Lanza las rejillas de experimentos de TSNR, varias corridas a la vez.

Cada corrida es un proceso `train.py --resume`: las terminadas se saltan y las
interrumpidas continúan, así que el comando se puede repetir hasta completar.

Rejillas:

    main     tabla B0-T2 (más B3 en (a) y la línea base G) sobre los conjuntos
             (a), (b) y (c), con 100, 1 000 y todas las muestras de
             entrenamiento y tres semillas. Modelo directo por defecto: la
             super-resolución x4 de GSNR, que tiene espacio nulo exacto y no
             conmuta con Hodge.
    forward  los otros modelos directos de GSNR con espacio nulo exacto
             (mosaico y Hadamard al 10 %, ninguno compatible) sobre (a) y (b),
             con todas las muestras.
    blur     tabla secundaria: el desenfoque gaussiano de GSNR sobre (a) y (b),
             con ruido en las medidas. Sin ruido el desenfoque no tiene espacio
             nulo (un filtro inverso lo reconstruye todo); con ruido, lo que
             queda por debajo se pierde de verdad. `eval.py` añade ahí el
             filtro de Wiener (W) como línea base lineal.

Para repetir una rejilla con otro operador o con otra red, `--extra`:

    python experiments.py --grid main --extra operator.type=kspace model.padding=circular

Por defecto solo se entrenan los dos métodos que se comparan, GSNR (`G`, la
línea base) y TSNR (`T2`); las variantes de la tabla completa (B1, B3, T1)
entran con `--methods all`. `TP` no es un método sino una configuración
(`configs/TP.yaml`, el TSNR propuesto: un filtro espectral por tipo de Hodge):
al nombrarlo se añade, junto a cada corrida de TSNR, la misma con ese filtro.

Uso:
    python experiments.py --grid forward --workers 2          # GSNR y TSNR
    python experiments.py --grid forward --dry                # solo lista las corridas
    python experiments.py --grid forward --seeds 0 1 2 3 4    # con cinco semillas
    python experiments.py --grid main --methods all           # la tabla completa (117 corridas)
    python experiments.py --grid main --methods G T2 TP       # GSNR, TSNR y el TSNR propuesto
"""
import argparse
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm

import train as tr

ROOT = Path(__file__).resolve().parent
SEEDS = (0, 1, 2)
DEFAULT_METHODS = ("G", "T2")       # GSNR (línea base) y TSNR: lo que se compara
PROPOSED = "TP"                     # configs/TP.yaml: las corridas de TSNR, con un filtro h_j(T_j) por tipo
N_TRAIN = (100, 1000, None)
KINDS = ("sol", "coupled", "indep")

# Los otros modelos directos de GSNR con espacio nulo exacto: nombre -> sustituciones
FORWARD = {
    "mosaic": ["operator.type=mosaic"],
    "cs": ["operator.type=cs"],
}

# Desenfoque con ruido 0.05 (el campo tiene RMS 1) y dos cortes de la SVD
# truncada. El corte reparte el error entre lo que la ec. 2 no puede arreglar
# (el ruido que A^+ amplifica en la parte medida) y lo que le toca a la red (la
# parte que A^+ descarta). Medido sobre validación de (a), en NRMSE:
#     corte 0.05: ruido amplificado 0.28, parte descartada 0.34
#     corte 0.1:  ruido amplificado 0.14, parte descartada 0.44
# y el filtro de Wiener se queda en 0.35.
BLUR = {
    "rc0.05": ["operator.type=blur", "operator.noise_std=0.05", "operator.rcond=0.05"],
    "rc0.1": ["operator.type=blur", "operator.noise_std=0.05", "operator.rcond=0.1"],
}


def methods_for(kind, grid="main"):
    if grid == "main":
        return ["B1", "T1", "T2", "G"] + (["B3"] if kind == "sol" else [])
    return ["B1", "T2", "G"] + (["T1"] if kind == "sol" else [])


def main_grid(seeds=SEEDS):
    """-> lista de (método, sustituciones), ordenada por semilla."""
    return [(m, [f"data.kind={kind}", f"data.n_train={'null' if n is None else n}", f"train.seed={seed}"])
            for seed in seeds for n in N_TRAIN for kind in KINDS for m in methods_for(kind)]


def forward_grid(seeds=SEEDS):
    return [(m, [f"data.kind={kind}", f"train.seed={seed}", *extra])
            for seed in seeds for extra in FORWARD.values() for kind in ("sol", "coupled")
            for m in methods_for(kind, "forward")]


def blur_grid(seeds=SEEDS):
    return [(m, [f"data.kind={kind}", f"train.seed={seed}", *extra])
            for seed in seeds for extra in BLUR.values() for kind in ("sol", "coupled")
            for m in methods_for(kind, "blur")]


GRIDS = {"main": main_grid, "forward": forward_grid, "blur": blur_grid}


def with_proposed(jobs):
    """`jobs` con, detrás de cada corrida de TSNR (T2), la misma con `configs/TP.yaml`."""
    return [job for m, o in jobs for job in ([(m, o), (PROPOSED, o)] if m == "T2" else [(m, o)])]


def select(jobs, methods=None, limit=None):
    """Corridas de `jobs` de los métodos `methods` (todos si es None), y solo las `limit` primeras."""
    if methods:
        known = [*tr.TRAINED, PROPOSED]
        unknown = sorted(set(methods) - set(known))
        if unknown:
            raise ValueError(f"métodos desconocidos: {unknown}; opciones: {known}")
        jobs = [(m, o) for m, o in jobs if m in methods]
    return jobs[:limit]


def job_config(method, overrides, out):
    return tr.load_config(tr.CONFIGS / f"{method}.yaml", [*overrides, f"out={Path(out).as_posix()}"])


def pending(jobs, out):
    """Corridas de `jobs` que aún no tienen summary.yaml."""
    return [(m, o) for m, o in jobs if not (tr.run_dir(job_config(m, o, out)) / "summary.yaml").exists()]


def launch(job, out, logs):
    method, overrides = job
    name = tr.run_name(job_config(method, overrides, out))
    cmd = [sys.executable, "-X", "utf8", str(ROOT / "train.py"), "--config", str(tr.CONFIGS / f"{method}.yaml"),
           "--resume", "--set", *overrides, f"out={Path(out).as_posix()}"]
    with open(logs / f"{name}.log", "a", encoding="utf-8") as log:
        code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT).returncode
    return name, code


def run_grid(jobs, out, workers=4):
    out = Path(out)
    logs = out.parent / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    todo = pending(jobs, out)
    print(f"{len(jobs)} corridas en la rejilla, {len(jobs) - len(todo)} ya terminadas, "
          f"{len(todo)} por hacer con {workers} procesos", flush=True)
    if not todo:
        return []
    done, failed, lock, t0 = [], [], threading.Lock(), time.time()
    # una barra por rejilla (cuenta corridas); el detalle de cada corrida va a su log
    bar = tqdm(total=len(todo), desc="corridas", unit="corrida", dynamic_ncols=True, disable=None)

    def work(job):
        name, code = launch(job, out, logs)
        with lock:
            (done if code == 0 else failed).append(name)
            n = len(done) + len(failed)
            elapsed = time.time() - t0
            eta = elapsed / n * (len(todo) - n)
            tr.say(f"[{n}/{len(todo)}] {'ok   ' if code == 0 else 'FALLO'} {name} | "
                   f"{elapsed / 60:.0f} min transcurridos, faltan ~{eta / 60:.0f} min")
            bar.update()
            bar.set_postfix_str(f"{len(failed)} fallidas" if failed else "")

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(work, todo))
    bar.close()
    if failed:
        print(f"{len(failed)} corridas fallaron (ver {logs}):\n  " + "\n  ".join(failed), flush=True)
    return failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lanza una rejilla de experimentos de TSNR.")
    parser.add_argument("--grid", choices=sorted(GRIDS), required=True)
    parser.add_argument("--workers", type=int, default=2, help="Corridas simultáneas")
    parser.add_argument("--out", type=str, default=str(ROOT / "results" / "runs"))
    parser.add_argument("--dry", action="store_true", help="Solo lista las corridas pendientes")
    parser.add_argument("--extra", nargs="*", default=[], metavar="CLAVE=VALOR",
                        help="Sustituciones añadidas a todas las corridas (para pruebas)")
    parser.add_argument("--limit", type=int, default=None, help="Solo las primeras N corridas (para pruebas)")
    parser.add_argument("--methods", nargs="+", default=list(DEFAULT_METHODS), metavar="MÉTODO",
                        help="Métodos a entrenar; por defecto G T2 (GSNR y TSNR). `all` = la tabla completa; "
                             "TP = el TSNR propuesto (configs/TP.yaml), en las mismas condiciones que T2")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS), metavar="SEMILLA",
                        help="Semillas de la rejilla (por defecto 0 1 2). Las corridas ya hechas se saltan, "
                             "así que `--seeds 0 1 2 3 4` solo entrena las dos nuevas")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error(f"semillas repetidas: {args.seeds}")
    methods = None if args.methods == ["all"] else args.methods
    jobs = GRIDS[args.grid](args.seeds)
    if methods and PROPOSED in methods:
        jobs = with_proposed(jobs)
    jobs = select([(m, [*o, *args.extra]) for m, o in jobs], methods, args.limit)
    if args.dry:
        todo = pending(jobs, args.out)
        for m, o in todo:
            print(tr.run_name(job_config(m, o, args.out)))
        print(f"{len(todo)} pendientes de {len(jobs)}")
    else:
        sys.exit(1 if run_grid(jobs, args.out, args.workers) else 0)

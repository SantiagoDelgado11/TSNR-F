"""Fase 5 (sin aprendizaje): ¿cuánto se recupera con máscaras independientes?

Sobre el conjunto (a), solenoidal. Con la misma máscara al 25 % en ambas
componentes (caso compatible) las medidas determinan el modo rotacional solo
en las frecuencias medidas. Con una máscara independiente por componente, la
restricción de divergencia nula liga las dos componentes en cada frecuencia, y
basta medir una. Hipótesis: la fracción de frecuencias recuperables sube del
25 % a cerca del 44 % (1 - 0,75^2).

Para cada semilla de máscara se calcula, en los dos casos:

  - la fracción de frecuencias con el modo rotacional determinado (conteo en
    Fourier, comprobado con la dimensión exacta de ker A ∩ solenoidal);
  - sobre los campos: el error de A^+ y, el de proyectar A^+ y al subespacio
    solenoidal (el «producto», que deja de explicar las medidas) y el del campo
    solenoidal de norma mínima que explica las medidas, cuyo error es la
    proyección de x sobre ker A ∩ solenoidal (gradiente conjugado).

Uso:
    python recoverable.py                     # validación y test, 5 semillas de máscara
"""
import argparse
import math
from pathlib import Path

import torch
import yaml

from tsnr.complex.grid import d0T, d1
from tsnr.data.cifar import DEFAULT_ROOT, CIFARFields
from tsnr.diagnostics import coupling, projector_matrices
from tsnr.hodge.projectors import TorusHodge
from tsnr.operators.kspace import KSpaceMask, random_mask
from tsnr.spectral.intersection import HodgeNullIntersection, mode_visibility, recoverable_fraction

SIZE = 32
Y_SEED = 100          # la máscara de la componente y usa la semilla 100 + semilla


def build_masks(seed, fraction, center, independent):
    mx = random_mask(SIZE, SIZE, fraction, center=center, seed=seed)
    my = random_mask(SIZE, SIZE, fraction, center=center, seed=Y_SEED + seed) if independent else mx
    return torch.stack([mx, my])


def norm(u):
    return u.pow(2).sum(dim=(1, 2, 3)).sqrt()


def mean_std(values):
    n = len(values)
    mean = sum(values) / n
    return mean, (math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1)) if n > 1 else 0.0)


def frequency_counts(mask, hodge):
    """Fracciones sobre las frecuencias k != 0."""
    n = SIZE * SIZE - 1
    union = (mask[0] + mask[1]) > 0
    return {"measured_x": (float(mask[0].sum()) - 1) / n, "measured_y": (float(mask[1].sum()) - 1) / n,
            "union": (float(union.sum()) - 1) / n, "recoverable": recoverable_fraction(mask, hodge, "c")}


@torch.no_grad()
def field_errors(mask, hodge, x, chunk=2500):
    """Errores medios por muestra sobre los campos `x` (solenoidales)."""
    op = KSpaceMask(mask).to(x.device)
    inter = HodgeNullIntersection(op, hodge)
    sums, iters, residual = {}, 0, 0.0
    for s in range(0, len(x), chunk):
        xb = x[s:s + chunk]
        y, nx = op(xb), norm(xb)
        x0 = op.pinv(y)                                   # B0
        xp = inter.sub(x0)                                # producto: Pi_C A^+ y
        xc = inter.consistent(y)                          # solenoidal de norma mínima que explica y
        iters, residual = max(iters, inter.iterations), max(residual, inter.residual)
        ny = y.abs().pow(2).sum(dim=(1, 2, 3)).sqrt()
        vals = {"nrmse_pinv": norm(x0 - xb) / nx,
                "nrmse_product": norm(xp - xb) / nx,
                "nrmse_intersection": norm(xc - xb) / nx,
                "energy_null": (norm(x0 - xb) / nx) ** 2,
                "energy_intersection": (norm(xc - xb) / nx) ** 2,
                "residual_product": (op(xp) - y).abs().pow(2).sum(dim=(1, 2, 3)).sqrt() / ny,
                "residual_intersection": (op(xc) - y).abs().pow(2).sum(dim=(1, 2, 3)).sqrt() / ny,
                "div_pinv": norm(d0T(x0)[:, None]) / nx,
                "div_intersection": norm(d0T(xc)[:, None]) / nx}
        for k, v in vals.items():
            sums[k] = sums.get(k, 0.0) + float(v.sum())
    out = {k: v / len(x) for k, v in sums.items()}
    out["cg_iterations"], out["cg_residual"] = iters, residual
    return out


def alternating_iterations(mask, hodge, x, tol=1e-6, limit=5000):
    """Iteraciones de proyecciones alternadas hasta error relativo `tol` frente al
    gradiente conjugado (para comparar los dos algoritmos)."""
    inter = HodgeNullIntersection(KSpaceMask(mask), hodge)
    exact = inter.project(x)
    v, scale = inter.sub(x), float(norm(x).max())
    for k in range(1, limit + 1):
        v = inter.sub(inter.op.null_proj(v))
        if float(norm(v - exact).max()) < tol * scale:
            return k, inter.iterations
    return None, inter.iterations


def make_figure(path, masks_dep, masks_ind, hodge, x):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    shift = lambda m: torch.fft.fftshift(m.to(torch.float32)).numpy()
    op_d, op_i = KSpaceMask(masks_dep), KSpaceMask(masks_ind)
    inter = HodgeNullIntersection(op_i, hodge)
    recs = {"verdad": x, "A⁺y, misma máscara": op_d.pinv(op_d(x)), "A⁺y, independientes": op_i.pinv(op_i(x)),
            "solenoidal consistente": inter.consistent(op_i(x))}
    recs["error (solenoidal consistente)"] = recs["solenoidal consistente"] - x
    rows = len(x)
    fig, axs = plt.subplots(rows + 1, 5, figsize=(13, 2.7 * (rows + 1)))
    tiles = [("máscara de u_x", shift(masks_ind[0])), ("máscara de u_y", shift(masks_ind[1])),
             ("alguna componente medida", shift((masks_ind[0] + masks_ind[1]) > 0)),
             ("modo rotacional determinado\n(independientes)", shift(mode_visibility(masks_ind, hodge, "c"))),
             ("modo rotacional determinado\n(misma máscara)", shift(mode_visibility(masks_dep, hodge, "c")))]
    for ax, (title, img) in zip(axs[0], tiles):
        ax.imshow(img, cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=9)
        ax.set_xticks([]), ax.set_yticks([])
    for i in range(rows):
        lim = float(d1(x[i:i + 1]).abs().max())
        for j, (label, u) in enumerate(recs.items()):
            axs[i + 1, j].imshow(d1(u[i:i + 1])[0].numpy(), cmap="RdBu_r", vmin=-lim, vmax=lim)
            axs[i + 1, j].set_xticks([]), axs[i + 1, j].set_yticks([])
            if i == 0:
                axs[i + 1, j].set_title(label, fontsize=9)
    fig.suptitle("Fase 5: máscaras al 25 % independientes por componente, conjunto (a). "
                 "Arriba, espacio k (centrado); abajo, vorticidad.", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    hodge = TorusHodge(SIZE, SIZE)
    data = {split: CIFARFields(split, "sol", root=args.data_root, dtype=torch.float64).tensor()
            for split in args.splits}
    report = {"fraction": args.fraction, "mask_seeds": list(range(args.seeds)), "y_seed_offset": Y_SEED,
              "prediction": 1 - (1 - args.fraction) ** 2, "cases": {}}
    for center in args.centers:
        for name, independent in (("misma máscara", False), ("independientes", True)):
            runs = []
            for seed in range(args.seeds):
                mask = build_masks(seed, args.fraction, center, independent)
                r = {"mask_seed": seed, **frequency_counts(mask, hodge)}
                for split, x in data.items():
                    r[split] = field_errors(mask, hodge, x)
                if seed == 0:
                    # dimensión exacta de ker A ∩ ran Pi_c con matrices densas (2048 x 2048)
                    PN, P = projector_matrices(KSpaceMask(mask), hodge)
                    c = coupling(PN, P)["modes"]["c"]
                    r["dense"] = {"dim_null_c": int(c["dim_null_mode"]), "kappa_tr_c": float(c["kappa_tr"]),
                                  "recoverable": 1 - int(c["dim_null_mode"]) / (SIZE * SIZE - 1)}
                    if independent:
                        alt, cg = alternating_iterations(mask, hodge, data[args.splits[0]][:64])
                        r["alternating_iterations_1e-6"], r["cg_iterations_64"] = alt, cg
                runs.append(r)
                print(f"centro {center}, {name}, semilla {seed}: recuperable {r['recoverable']:.4f}"
                      + "".join(f" | {s}: A+y {r[s]['nrmse_pinv']:.4f} -> intersección "
                                f"{r[s]['nrmse_intersection']:.4f}" for s in data), flush=True)
            report["cases"][f"centro {center} · {name}"] = {"center": center, "independent": independent,
                                                           "runs": runs}
    with open(out / "fase5.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(report, f, sort_keys=False, allow_unicode=True)

    lines = ["# Fase 5: máscaras independientes por componente (sin aprendizaje)", "",
             f"Conjunto (a), 32 × 32, {args.fraction:.0%} de frecuencias por componente, {args.seeds} semillas de "
             f"máscara (media ± desviación). Predicción de la hipótesis: {report['prediction']:.4f}.", "",
             "## Frecuencias recuperables (modo rotacional determinado por las medidas)", "",
             "| Caso | Medidas por componente | Alguna componente medida | Recuperables | Exacto, semilla 0 (denso) | "
             "κ_tr del producto, semilla 0 |", "|---|---|---|---|---|---|"]
    pm = lambda vals: "{:.4f} ± {:.4f}".format(*mean_std(vals))
    for case, c in report["cases"].items():
        rs = c["runs"]
        lines.append(f"| {case} | {pm([r['measured_x'] for r in rs])} | {pm([r['union'] for r in rs])} | "
                     f"{pm([r['recoverable'] for r in rs])} | {rs[0]['dense']['recoverable']:.4f} | "
                     f"{rs[0]['dense']['kappa_tr_c']:.4f} |")
    lines += ["", "«Centro c»: bloque de frecuencias bajas siempre medido en las dos componentes "
              "(`random_mask(center=c)`; 4 es el valor de todo el proyecto: 5 × 5 frecuencias; 0 deja solo el DC). "
              "κ_tr = tr(Π_c P_N Π_c)/tr(Π_c) es lo que el producto P_N·Π_c da por invisible."]
    for split in data:
        lines += ["", f"## Error de reconstrucción sobre {split} ({len(data[split])} campos)", "",
                  "| Caso | NRMSE A⁺y | NRMSE Π_C A⁺y (producto) | NRMSE solenoidal consistente | Energía en ker A | "
                  "Energía en ker A ∩ sol | Residuo del producto | Residuo consistente |", "|---|---|---|---|---|---|---|---|"]
        for case, c in report["cases"].items():
            col = lambda k: pm([r[split][k] for r in c["runs"]])
            lines.append(f"| {case} | {col('nrmse_pinv')} | {col('nrmse_product')} | {col('nrmse_intersection')} | "
                         f"{col('energy_null')} | {col('energy_intersection')} | {col('residual_product')} | "
                         f"{max(r[split]['residual_intersection'] for r in c['runs']):.1e} |")
    ind = [c for c in report["cases"].values() if c["independent"]][0]["runs"][0]
    lines += ["", "Energías: fracción media de |x|² que las medidas no determinan. Residuo: |A x̂ − y| / |y|.", "",
              f"Algoritmos (semilla 0, 64 campos): proyecciones alternadas, {ind['alternating_iterations_1e-6']} "
              f"iteraciones hasta error relativo 1e-6; gradiente conjugado, {ind['cg_iterations_64']} iteraciones "
              "hasta residuo 1e-12.", ""]
    (out / "fase5.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")

    split = args.splits[0]
    make_figure(out / "fase5.png", build_masks(0, args.fraction, args.centers[0], False),
                build_masks(0, args.fraction, args.centers[0], True), hodge, data[split][:3])
    print("\n".join(lines))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--fraction", type=float, default=0.25)
    parser.add_argument("--seeds", type=int, default=5, help="Número de semillas de máscara")
    parser.add_argument("--centers", type=int, nargs="+", default=[4, 0], help="Bloque central siempre medido")
    parser.add_argument("--splits", type=str, nargs="+", default=["val", "test"])
    parser.add_argument("--data_root", type=str, default=str(DEFAULT_ROOT))
    parser.add_argument("--out", type=str, default=str(Path(__file__).resolve().parent / "docs" / "resultados"))
    parser.add_argument("--threads", type=int, default=None, help="Hilos de CPU (por defecto, todos)")
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    main(args)

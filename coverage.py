"""Curva de cobertura de la línea base GSNR sobre los campos de CIFAR-10.

Cobertura C(p) = energía del espacio nulo que capturan los modos de S (la
fracción `p` de los más suaves) / energía total del espacio nulo, promediada
por muestra (ec. 9 de GSNR). También da el techo de la reconstrucción
x0 + S^T S x (el NRMSE que quedaría con una predicción perfecta de S x).

Solo sirve para elegir `gsnr.p` en la línea base GSNR; los métodos TSNR no usan
S. Se calcula sobre validación: el test no se toca hasta la evaluación final.
El operador de medida es el de configs/base.yaml, con las sustituciones de
`--set`; S es la misma que construye `train.py` para el método G.

Uso:
    python coverage.py                                   # super-resolución x4 de GSNR
    python coverage.py --set operator.type=cs            # Hadamard al 10 %
    python coverage.py --set operator.type=blur          # desenfoque (corte 0.05)
"""
import argparse
from pathlib import Path

import torch
import yaml

from tsnr.data.cifar import DEFAULT_ROOT, KINDS, CIFARFields
from tsnr.spectral.graphmodes import GraphNullModes, null_spectrum
from tsnr.spectral.nullmodes import SmoothNullModes

from train import build_operator, gsnr_modes, load_config, operator_tag, pick_device

P_GRID = (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
LABELS = {"sol": "(a) solenoidal", "coupled": "(b) mixto acoplado", "indep": "(c) mixto independiente"}


def energy(u):
    return u.pow(2).sum(dim=(1, 2, 3))


def s_factory(cfg, op, dtype=torch.float64):
    """-> (función p -> S, descripción): la S del método G para el operador de `cfg`."""
    o, g, n = cfg["operator"], cfg["gsnr"], cfg["data"]["size"]
    if o["type"] in ("blur", "kspace"):
        mask = (op.measured if o["type"] == "blur" else op.mask).cpu()
        modes = gsnr_modes(cfg)
        return (lambda p: SmoothNullModes(mask, p, modes)), "modos de Hodge " + "+".join(modes)
    spectrum = null_spectrum(op, (n, n), g["graph"])         # una sola autodescomposición para todos los p
    return (lambda p: GraphNullModes(op, (n, n), p, g["graph"], dtype=dtype, spectrum=spectrum),
            f"grafo de 4 vecinos ({g['graph']})")


def coverage_curve(x, op, make_S, p_grid=P_GRID):
    """-> (lista de dicts con p, p_eff, rank, coverage y nrmse_ceiling, energía nula / total)."""
    null = op.null_proj(x)
    e_x, e_null = energy(x), energy(null)
    rows = []
    for p in p_grid:
        S = make_S(p).to(x.device)
        left = energy(null - S.project(x))            # lo que S no alcanza
        rows.append({"p": p, "p_eff": S.p_eff, "rank": S.rank,
                     "coverage": float((1 - left / e_null).mean()),
                     "nrmse_ceiling": float((left / e_x).sqrt().mean())})
    return rows, float((e_null / e_x).mean())


def main(args):
    base = load_config(None, ["method=G", *args.set])
    device = pick_device(args.device)
    tag = "_".join(operator_tag(base["operator"]))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {"split": "val", "operator": dict(base["operator"]), "curves": {}}
    for kind in KINDS:
        cfg = load_config(None, ["method=G", *args.set, f"data.kind={kind}"])
        op, _, _ = build_operator({**cfg, "method": "T2"}, device)          # sin S: se construye abajo
        make_S, what = s_factory(cfg, op)
        x = CIFARFields("val", kind, root=args.data_root, dtype=torch.float64).tensor(device)
        rows, null_fraction = coverage_curve(x, op, make_S)
        report["curves"][kind] = {"S": what, "null_energy_fraction": null_fraction, "rows": rows}
        print(f"{LABELS[kind]}: {what}, energía nula / total = {null_fraction:.3f}")
        for r in rows:
            print(f"   p={r['p']:<5} rango={r['rank']:<5} cobertura={r['coverage']:.4f} "
                  f"techo NRMSE={r['nrmse_ceiling']:.4f}")
    with open(out / f"cobertura_{tag}.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(report, f, sort_keys=False, allow_unicode=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for kind, c in report["curves"].items():
        ps = [r["p"] for r in c["rows"]]
        axs[0].plot(ps, [r["coverage"] for r in c["rows"]], marker="o", ms=3, label=LABELS[kind])
        axs[1].plot(ps, [r["nrmse_ceiling"] for r in c["rows"]], marker="o", ms=3, label=LABELS[kind])
    axs[0].set(xlabel="p (fracción de modos nulos en S)", ylabel="cobertura C(p)", title="Cobertura")
    axs[1].set(xlabel="p (fracción de modos nulos en S)", ylabel="NRMSE con S x perfecto",
               title="Techo de la línea base GSNR", yscale="log")
    for ax in axs:
        ax.grid(alpha=0.3)
    axs[0].legend(frameon=False)
    fig.suptitle(f"Validación de CIFAR-10, operador {tag}")
    fig.tight_layout()
    fig.savefig(out / f"cobertura_{tag}.png", dpi=130)
    plt.close(fig)
    print(f"guardado en {out} (cobertura_{tag}.yaml y .png)")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--set", nargs="*", default=[], metavar="CLAVE=VALOR",
                        help="Sustituciones sobre configs/base.yaml, por ejemplo operator.type=sr")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--data_root", type=str, default=str(DEFAULT_ROOT))
    parser.add_argument("--out", type=str, default=str(Path(__file__).resolve().parent / "docs" / "resultados"))
    main(parser.parse_args())

"""TSNR propuesto: un filtro espectral propio por tipo de Hodge.

    x_hat = A^+ y + sum_j P_N h_j(T_j) Pi_j G_j,      T_j = P_N Pi_j L_k Pi_j P_N
"""
import pytest
import torch
import yaml

import eval as ev
import eval_images as ei
import experiments as ex
import train as tr
from conftest import TOL, blob_fields, rand_field
from test_train import config, toy
from tsnr.hodge.projectors import TorusHodge
from tsnr.hodge.scalar import ScalarHodge
from tsnr.layer import TSNRLayer
from tsnr.metrics import count_parameters
from tsnr.operators.superres import Downsampling
from tsnr.spectral.chebfilter import build_filter
from tsnr.spectral.chebyshev import cheb_apply

N = 8                       # campos de 8 x 8 aristas por componente: 128 incógnitas, se puede todo en denso
SIZE = 2 * N * N
SMALL = [f"data.size={N}", "operator.factor=2", "model.base_channel=8", "device=cpu"]
CELEBA = tr.CONFIGS / "celeba"


def proposed(*extra):
    return tr.load_config(tr.CONFIGS / "TP.yaml", ["model.base_channel=8", "device=cpu", *extra])


def small():
    """Super-resolución x2 sobre el toro de 8 x 8, en float64: (op, hodge)."""
    op, hodge, _ = tr.build_operator(proposed(*SMALL), "cpu")
    return op.double(), hodge


def dense(fn):
    basis = torch.eye(SIZE, dtype=torch.float64).reshape(SIZE, 2, N, N)
    return fn(basis).reshape(SIZE, SIZE).T.contiguous()


def test_component_laplacians_split_the_hodge_laplacian(shape, gen):
    """L_j = Pi_j L Pi_j: d0 d0^T para el gradiente, d1^T d1 para el rotacional y nada para el armónico."""
    hodge = TorusHodge(*shape)
    u = rand_field(gen, *shape)
    parts = {j: hodge.component_laplacian(j, u) for j in hodge.modes}
    for j, part in parts.items():
        assert (part - hodge.project(j, hodge.laplacian(hodge.project(j, u)))).abs().max() < TOL
    assert (sum(parts.values()) - hodge.laplacian(u)).abs().max() < TOL and parts["h"].abs().max() == 0
    # con k = 0 solo hay un tipo con laplaciano: L_c = L_0
    scalar = ScalarHodge(*shape)
    x = torch.randn(2, 3, *shape, generator=gen, dtype=torch.float64)
    assert (scalar.component_laplacian("c", x) - scalar.laplacian(x)).abs().max() == 0
    assert (scalar.laplacian(x) - scalar.project("c", scalar.laplacian(scalar.project("c", x)))).abs().max() < TOL
    assert scalar.component_laplacian("h", x).abs().max() == 0
    for bad in (lambda: hodge.component_laplacian("x", u), lambda: scalar.component_laplacian("g", x)):
        with pytest.raises(ValueError):
            bad()


def test_type_filter_is_a_function_of_its_own_operator(gen):
    """Contra la autodescomposición densa: F_j = P_N h(T_j) P_N con T_j = P_N Pi_j L Pi_j P_N."""
    op, hodge = small()
    P, L = dense(op.null_proj), dense(hodge.laplacian)
    F = {}
    for j in ("g", "c"):
        filt = build_filter(op, hodge, "component", "step", cutoff=3.0, degree=30, mode=j)
        Pi = dense(lambda v: hodge.project(j, v))
        T = P @ Pi @ L @ Pi @ P
        assert (dense(filt.T) - T).abs().max() < TOL
        lam, V = torch.linalg.eigh(T)
        assert lam.min() > -TOL and lam.max() < hodge.lmax + TOL          # espectro en [0, lmax]: el del polinomio
        F[j] = dense(filt)
        assert (F[j] - P @ (V * filt.response(lam)) @ V.T @ P).abs().max() < TOL
        # T_j empieza y acaba en P_N: P_N h(T_j) v = P_N h(T_j) P_N v, la fórmula tal cual
        v = rand_field(gen, N, N)
        as_written = op.null_proj(cheb_apply(filt.T, v, filt.coeffs, 0.0, filt.lmax))
        assert (as_written - filt(v)).abs().max() < TOL and op(filt(v)).abs().max() < TOL
    # cada tipo tiene su operador: los filtros no coinciden, ni entre sí ni con el de un solo laplaciano
    whole = dense(build_filter(op, hodge, "graph", "step", cutoff=3.0, degree=30))
    assert (F["g"] - F["c"]).abs().max() > 0.1 and (whole - F["g"] - F["c"]).abs().max() > 0.1
    with pytest.raises(ValueError):
        build_filter(op, hodge, "component", "step", cutoff=3.0)          # falta decir de qué tipo
    with pytest.raises(ValueError):
        build_filter(op, hodge, "component", "step", cutoff=3.0, mode="x")


def test_each_type_gets_its_own_cutoff():
    """El corte se calibra por tipo: la fracción p de lo que esa cabeza puede poner en el espacio nulo."""
    op, hodge = small()
    P = dense(op.null_proj)
    cutoffs = {}
    for j in ("g", "c"):
        filt = build_filter(op, hodge, "component", "step", p=0.6, shape=(2, N, N), mode=j)
        Pi = dense(lambda v: hodge.project(j, v))
        passed = torch.trace(Pi @ dense(filt) @ Pi) / torch.trace(Pi @ P @ Pi)
        assert abs(float(passed) - 0.6) < 0.08                            # la traza se estima con 8 vectores
        cutoffs[j] = filt.cutoff
    assert abs(cutoffs["g"] - cutoffs["c"]) > 0.05 and all(0 < c < hodge.lmax for c in cutoffs.values())


def test_with_one_type_it_is_the_filter_of_gsnr_chebyshev(gen):
    """k = 0: T_c = P_N L_0 P_N. El filtro por tipo es el del grafo, y GSNR queda como el caso de un tipo."""
    op, hodge = Downsampling(4).double(), ScalarHodge(16, 16)
    x = torch.randn(2, 3, 16, 16, generator=gen, dtype=torch.float64)
    graph = build_filter(op, hodge, "graph", "step", p=0.8, shape=(3, 16, 16))
    typed = build_filter(op, hodge, "component", "step", p=0.8, shape=(3, 16, 16), mode="c")
    assert abs(graph.cutoff - typed.cutoff) < 0.05
    same = [build_filter(op, hodge, lap, "step", cutoff=3.0, mode="c") for lap in ("graph", "component")]
    assert (same[0](x) - same[1](x)).abs().max() < TOL
    # y en la configuración de una tarea de imágenes: una cabeza filtrada (c) y la de la media
    cfg = tr.load_config(CELEBA / "demosaic_128.yaml", ["cheb.heads=true", "cheb.laplacian=component",
                                                        "cheb.learnable=true", "model.heads=auto", "data.size=16",
                                                        "gsnr.p=0.8"])
    net = tr.build_net(cfg, *tr.build_operator(cfg, "cpu"))
    assert net.layer.modes == ("c", "h") and sorted(net.layer.filters) == ["c"]
    assert tr.run_name(cfg).endswith("_hfchebstepp0.8w0.5d20Ljlearn_8nn_seed0")
    assert ei.variant(cfg) == ("TSNR (filtro h_j(T_j) propio de cada tipo: escalón, p = 0.8, grado 20, "
                               "coeficientes aprendidos)")


def test_layer_applies_one_filter_per_type(gen):
    """x_hat = A^+ y + sum_j P_N h_j(T_j) Pi_j G_j: se cumple A x_hat = y y con h = 1 es la capa de la ec. 2."""
    op, hodge = small()
    cfg = proposed(*SMALL, "data.kind=coupled")
    filters = tr.head_filters(cfg, op, hodge)
    assert sorted(filters) == ["c", "g"] and all(f.learnable for f in filters.values())
    filters = {j: f.double() for j, f in filters.items()}
    y = op(rand_field(gen, N, N))
    out = {j: rand_field(gen, N, N) for j in hodge.modes}
    with torch.no_grad():
        x_hat = TSNRLayer(op, hodge, filters=filters)(y, out)
        ref = (op.pinv(y) + sum(filters[j](hodge.project(j, out[j])) for j in ("g", "c"))
               + op.null_proj(hodge.project("h", out["h"])))
        plain = TSNRLayer(op, hodge)(y, out)
        ones = {j: build_filter(op, hodge, "component", "identity", mode=j) for j in ("g", "c")}
        assert (x_hat - ref).abs().max() < 1e-5 and (op(x_hat) - y).abs().max() < 1e-5
        assert (x_hat - plain).abs().max() > 0.1                          # los filtros sí cambian la reconstrucción
        assert (TSNRLayer(op, hodge, filters=ones)(y, out) - plain).abs().max() < TOL


def test_physics_switches_off_the_gradient_head():
    """`model.heads: auto`: con un campo solenoidal (Pi_g x = 0) la cabeza gradiente no existe."""
    nets = {}
    for kind in ("sol", "coupled"):
        cfg = proposed(f"data.kind={kind}")
        op, hodge, S = tr.build_operator(cfg, "cpu")
        nets[kind] = tr.build_net(cfg, op, hodge, S)
        expected = ("c", "h") if kind == "sol" else ("g", "c", "h")
        assert tr.active_modes(cfg, hodge) == nets[kind].layer.modes == expected
        assert sorted(nets[kind].layer.filters) == sorted(set(expected) - {"h"})
        assert tr.run_name(cfg).endswith("_hfchebstepp0.6w0.5d20Ljlearn_nog_seed0" if kind == "sol"
                                         else "_hfchebstepp0.6w0.5d20Ljlearn_seed0")
        y = op(blob_fields(3, 0, n=32, mixed=kind != "sol"))
        with torch.no_grad():
            assert (op(nets[kind](y)) - y).abs().max() < 1e-4
        # sin `auto` siguen las tres cabezas, como en el TSNR de hoy
        every = proposed(f"data.kind={kind}", "model.heads=all")
        assert tr.active_modes(every, hodge) == ("g", "c", "h") and "nog" not in tr.run_name(every)
        plain = tr.load_config(tr.CONFIGS / "T2.yaml", [f"data.kind={kind}", "model.base_channel=8", "device=cpu"])
        assert tr.active_modes(plain, hodge) == ("g", "c", "h")
        # mismo tronco: solo se añaden los 21 coeficientes de cada filtro
        assert count_parameters(nets[kind]) == count_parameters(tr.build_net(plain, op, hodge, S)) + 21 * (len(expected) - 1)
    t1 = tr.load_config(tr.CONFIGS / "T1.yaml")
    assert tr.active_modes(t1, TorusHodge(32, 32)) == ("c", "h")
    for bad in (["cheb.laplacian=component"], ["model.heads=auto", "method=B1"], ["model.heads=auto", "method=G"],
                ["model.heads=none"]):
        with pytest.raises(ValueError):
            tr.load_config(None, bad)


def test_launcher_adds_the_proposed_runs_next_to_tsnr(tmp_path):
    jobs = ex.main_grid((0,))
    assert all(m != ex.PROPOSED for m, _ in jobs)                          # no entra si no se pide
    chosen = ex.select(ex.with_proposed(jobs), ["G", "T2", "TP"])
    assert [m for m, _ in chosen[:3]] == ["T2", "TP", "G"] and chosen[0][1] == chosen[1][1]
    assert {m: sum(1 for k, _ in chosen if k == m) for m in ("G", "T2", "TP")} == {"G": 9, "T2": 9, "TP": 9}
    cfgs = [ex.job_config(m, o, tmp_path) for m, o in chosen]
    assert len({tr.run_name(c) for c in cfgs}) == 27                       # cada corrida en su carpeta
    assert all(ev.report_method(c) == m for c, (m, _) in zip(cfgs, chosen))
    assert len(ex.pending(chosen, tmp_path)) == 27
    with pytest.raises(ValueError):
        ex.select(jobs, ["TX"])


def test_proposed_tsnr_trains_and_has_its_own_row_in_the_report(tmp_path):
    data = toy(mixed=True)
    short = ["data.kind=coupled", "train.steps=60", "train.eval_every=30"]
    for method in ("G", "T2", "TP"):
        for seed in (0, 1):
            history = tr.fit(config(tmp_path / "runs", method, *short, f"train.seed={seed}"), data)
            assert len(history) == 2 and history[-1]["val_nrmse"] < 1
    runs = sorted(p.name for p in (tmp_path / "runs").iterdir())
    assert len(runs) == 6 and sum("Ljlearn" in r for r in runs) == 2
    # cada tipo aprende su filtro: las dos respuestas quedan guardadas, y no son la misma
    run = next(p for p in (tmp_path / "runs").iterdir() if "Ljlearn" in p.name)
    response = yaml.safe_load((run / "summary.yaml").read_text(encoding="utf-8"))["cheb_response"]
    assert sorted(response) == ["h_c", "h_g"] and response["h_c"]["cutoff"] != response["h_g"]["cutoff"]
    assert max(abs(a - b) for a, b in zip(response["h_c"]["h"], response["h_g"]["h"])) > 1e-3
    assert ev.report_method(tr.read_run_config(run)) == "TP" and tr.read_run_config(run)["method"] == "T2"

    fields, train = {"coupled": data["val"]}, {"coupled": data["train"]}
    table, diffs, files, versus = ev.write_report(tmp_path / "runs", tmp_path / "informe", "val", "cpu",
                                                  fields=fields, train_fields=train)
    (key, methods), = table.items()
    assert list(methods) == ["B0", "W", "G", "T2", "TP"] and methods["TP"]["n"] == methods["T2"]["n"] == 2
    assert methods["TP"]["n_params"][0] == methods["T2"]["n_params"][0] + 42
    assert list(diffs[key]) == ["T2 - G", "TP - G", "TP - T2"]
    text = (tmp_path / "informe" / "tabla_val.md").read_text(encoding="utf-8")
    assert "| TSNR propuesto | 2 |" in text and "| TSNR | 2 |" in text and versus in text
    for title in (ev.PAIR_TITLE, ev.pair_title(("TP", "G")), ev.pair_title(("TP", "T2"))):
        assert f"# {title}" in text
    assert ev.pair_title(("TP", "T2")).startswith("TSNR propuesto − TSNR, ") and text.count(ev.PAIR_NOTE) == 1
    assert "| NRMSE | PSNR (dB) | SSIM | Semillas | TSNR propuesto gana en |" in ev.proposed_tables(
        [r for r in ev.collect(tmp_path / "runs", "val", "cpu", fields, train)])
    assert all(f.exists() for f in files) and "curvas_coupled.png" in {f.name for f in files}
    # sin corridas del propuesto, el informe es el de siempre
    assert ev.proposed_tables([r for r in ev.collect(tmp_path / "runs", "val", "cpu", fields, train)
                               if r["method"] != "TP"]) == ""

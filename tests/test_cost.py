"""Coste computacional: conteo de operaciones, memoria guardada, frente de Pareto y tabla del informe."""
import pytest
import torch
import yaml

import eval_images as ei
import train as tr
from test_celeba import CONFIGS, FAST, toy_images
from tsnr import cost as tc

LABEL = "demosaicing (Bayer) · 16 × 16 · ruido σ = 0.001"


def images(count, seed):
    """Imágenes de prueba en [0, 1] (las de `toy_images` vienen en uint8, como las guarda el loader)."""
    return toy_images(count, seed, 16).float() / 255


def build(method, *extra, task="demosaic_128"):
    cfg = tr.load_config(CONFIGS / f"{task}.yaml", [f"method={method}", *FAST, *extra])
    op, hodge, S = tr.build_operator(cfg, torch.device("cpu"))
    return cfg, tr.build_net(cfg, op, hodge, S).eval(), op, hodge


def train(tmp_path, method, *extra):
    cfg = tr.load_config(CONFIGS / "demosaic_128.yaml", [f"method={method}", *FAST, f"out={tmp_path.as_posix()}", *extra])
    tr.fit(cfg, {"train": toy_images(96, 1, 16), "val": toy_images(32, 2, 16)})
    return tr.run_dir(cfg)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    out = tmp_path_factory.mktemp("cost_runs")
    for method in ("T2", "G", "GC"):
        train(out, method)
    return out


@torch.no_grad()
def counts_of(method, *extra):
    cfg, model, op, hodge = build(method, *extra)
    y = op.measure(images(4, 3))
    with tc.count_operations(model, op, hodge) as counts:
        expected = model(y)
    # al salir no queda nada parcheado y el modelo da lo mismo
    assert all(attr not in vars(obj) for obj, attr, _ in tc._targets(model, op, hodge) if attr != "laplacian")
    assert torch.equal(model(y), expected)
    return {k: v for k, v in counts.items() if v}, cfg


def test_operations_per_reconstruction_follow_the_formulas():
    # ec. 2 con k=0: A^+ y + P_N Pi_c G_c + P_N Pi_h G_h, y la red sobre A^T y
    assert counts_of("T2")[0] == {"net": 1, "AT": 1, "pinv": 1, "PN": 2, "Pi": 2}
    # GSNR: A^+ y + S^T S G
    assert counts_of("G")[0] == {"net": 1, "AT": 1, "pinv": 1, "STS": 1}
    # GSNR-Chebyshev de grado K: P_N h(T) P_N con T = P_N L P_N -> K laplacianos y 2 K + 2 proyecciones
    counts, cfg = counts_of("GC")
    K = cfg["cheb"]["degree"]
    assert counts == {"net": 1, "AT": 1, "pinv": 1, "PN": 2 * K + 2, "L": K}
    counts, _ = counts_of("GC", "cheb.degree=6")
    assert counts["L"] == 6 and counts["PN"] == 14
    assert tc.operations_text({"net": 1, "AT": 1, "pinv": 1, "PN": 2, "Pi": 2}) == "red 1 · Aᵀ 1 · A⁺ 1 · P_N 2 · Π 2"
    assert tc.operations_text({}) == "—"


def test_nested_calls_are_not_counted_twice():
    """P_N cuenta una vez aunque por dentro aplique A y A^+ (el operador base lo hace así)."""
    _, _, op, hodge = build("T2", task="sr4_128")
    x = images(2, 5)
    with tc.count_operations(None, op, hodge) as counts:
        op.null_proj(x)
        op.pinv(op(x))
    assert {k: v for k, v in counts.items() if v} == {"PN": 1, "A": 1, "pinv": 1}


def test_only_dense_gsnr_stores_matrices():
    _, tsnr, op, _ = build("T2")
    _, gsnr, _, _ = build("G")
    _, cheb, _, _ = build("GC")
    base = tc.stored_bytes(op)                                              # la máscara de Bayer
    assert tc.stored_bytes(tsnr) == base
    assert tc.stored_bytes(gsnr) == base + 4 * gsnr.S.rank * 16 * 16        # V: rango x HW en float32
    assert tc.stored_bytes(cheb) - base == cheb.filter.coeffs.numel() * cheb.filter.coeffs.element_size()
    assert tc.parameter_bytes(tsnr) == tc.parameter_bytes(gsnr) == tc.parameter_bytes(cheb) > 0


@torch.no_grad()
def test_inference_cost_separates_the_layer_from_the_network():
    _, model, op, hodge = build("T2")
    y = op.measure(images(8, 3))
    cost = tc.inference_cost(lambda v: model(v), model, op, hodge, y, repeats=3, warmup=1)
    assert cost["operations"] == {"net": 1, "AT": 1, "pinv": 1, "PN": 2, "Pi": 2} and cost["batch"] == 8
    assert 0 < cost["layer_ms_per_image"] <= cost["ms_per_image"]
    assert cost["gpu_inference_gb"] is None                                 # en CPU no hay pico de GPU
    assert "forward" not in vars(model.unet)                                # la red vuelve a evaluarse
    reference = tc.inference_cost(lambda v: op.pinv(v), None, op, hodge, y, repeats=3, warmup=1)
    assert reference["operations"] == {"pinv": 1} and reference["layer_ms_per_image"] == reference["ms_per_image"]


def test_pareto_front():
    # (calidad, coste): el tercero pierde contra el segundo (misma calidad, más coste) y el último contra el cuarto
    points = [(10, 0.1), (30, 1.0), (30.02, 1.5), (31, 2.0), (29, 3.0)]
    assert tc.pareto_optimal(points, 0.05, [(0.05, 0.0)]) == [True, True, False, True, False]
    # sin tolerancia, 30.02 > 30 y deja de estar dominado
    assert tc.pareto_optimal(points) == [True, True, True, True, False]
    # varios costes: igual calidad, más rápido pero con más memoria -> ninguno domina
    assert tc.pareto_optimal([(30, 1.0, 100.0), (30, 2.0, 0.0)]) == [True, True]
    assert tc.pareto_optimal([(30, 1.0, 100.0), (30, 1.0, 0.0)]) == [False, True]
    # el suelo absoluto: 0.3 s frente a 0.1 s de preparación es empate con un suelo de 1 s
    assert tc.pareto_optimal([(30, 0.3), (30, 0.1)], 0.0, [(0.1, 1.0)]) == [True, True]
    assert tc.pareto_optimal([]) == [] and tc.pareto_optimal([(1, 1)]) == [True]


def test_training_summary_records_setup_time_and_gpu_peak(runs):
    for run in runs.iterdir():
        summary = yaml.safe_load((run / "summary.yaml").read_text(encoding="utf-8"))
        assert summary["setup_seconds"] >= 0 and summary["gpu_peak_gb"] is None      # entrenadas en CPU


def test_report_with_cost_table(runs, tmp_path, monkeypatch):
    test = {16: toy_images(40, 9)}
    plain, _ = ei.write_report(runs, tmp_path / "sin", "test", "cpu", fields=test)
    table, files = ei.write_report(runs, tmp_path / "con", "test", "cpu", fields=test, cost=True, cost_batch=4)
    assert table == plain                                                   # medir el coste no cambia la calidad
    text = files[0].read_text(encoding="utf-8")
    assert "# Coste computacional" in text and "cpu · lote 4" in text and "Óptimo" in text
    assert "# Coste computacional" not in (tmp_path / "sin" / "tabla_test.md").read_text(encoding="utf-8")
    rows = yaml.safe_load(files[1].read_text(encoding="utf-8"))
    costs = ei.cost_table(rows)
    assert list(costs) == [(LABEL, 96)]
    entries = costs[(LABEL, 96)]
    by_method = {e["method"]: e for e in entries.values()}
    assert list(by_method) == ["B0", "G", "GC", "T2"]                       # los techos no son métodos: sin coste
    assert by_method["B0"]["operations"] == {"pinv": 1} and by_method["B0"]["train_seconds"] is None
    assert by_method["B0"]["optimal"] and by_method["B0"]["n_params"] == 0  # nada es más barato que A⁺y
    assert by_method["T2"]["operations"] == {"net": 1, "AT": 1, "pinv": 1, "PN": 2, "Pi": 2}
    assert by_method["G"]["operations"]["STS"] == 1 and by_method["GC"]["operations"]["L"] == 20
    assert by_method["G"]["stored_mb"] > by_method["T2"]["stored_mb"] and by_method["T2"]["stored_mb"] < 0.01
    for method in ("T2", "G", "GC"):
        e = by_method[method]
        assert e["train_seconds"] > 0 and e["train_steps"] == 18 and e["setup_seconds"] > 0
        assert 0 < e["layer_ms_per_image"] <= e["ms_per_image"] and isinstance(e["optimal"], bool)
        assert e["gpu_inference_gb"] is None and e["train_gpu_peak_gb"] is None
    for line in text.split("# Coste computacional")[1].splitlines():
        if line.startswith("| ") and not line.startswith("| Método"):
            assert line.count("|") == 14 and line.rstrip(" |").endswith(("sí", "no"))
    # las medidas quedan en cada corrida, por equipo y lote, y se reutilizan
    for run in runs.iterdir():
        saved = yaml.safe_load((run / "cost.yaml").read_text(encoding="utf-8"))
        assert list(saved) == ["cpu · lote 4"] and set(saved["cpu · lote 4"]) == {"B0", tr.read_run_config(run)["method"]}
    monkeypatch.setattr(ei, "measure_cost", lambda *a, **k: pytest.fail("el coste ya estaba medido"))
    again = yaml.safe_load(ei.write_report(runs, tmp_path / "con", "test", "cpu", fields={16: None}, cost=True,
                                           cost_batch=4)[1][1].read_text(encoding="utf-8"))
    assert again == rows


def test_optimal_uses_quality_and_every_cost():
    """Con la misma calidad, el método sin preparación ni matrices deja fuera al que las necesita."""
    def row(method, psnr, ms, setup, stored):
        return {"variant": ei.LABELS[method], "method": method, "task": "t", "size": 16, "n_train": 10, "seed": 0,
                "metrics": {"psnr": psnr, "n_params": 0 if method == "B0" else 5},
                "cost": {"operations": {}, "batch": 4, "measured_on": "cpu · lote 4", "ms_per_image": ms,
                         "layer_ms_per_image": ms, "stored_mb": stored, "gpu_inference_gb": None,
                         "setup_seconds": setup}}
    rows = [row("B0", 10.0, 0.01, 0.0, 0.0), row("G", 30.0, 1.0, 60.0, 500.0), row("T2", 30.02, 1.02, 0.1, 0.0)]
    flags = {e["method"]: e["optimal"] for e in ei.cost_table(rows)[("t", 10)].values()}
    assert flags == {"B0": True, "G": False, "T2": True}
    # si GSNR diera claramente más calidad, los dos estarían en el frente
    rows[1] = row("G", 31.0, 1.0, 60.0, 500.0)
    assert all(e["optimal"] for e in ei.cost_table(rows)[("t", 10)].values())
    assert ei.cost_markdown({}) == ""

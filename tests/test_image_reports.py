"""Informes sobre imágenes: tabla por componentes, curva de pocos datos y cambio de resolución."""
import pytest
import torch
import yaml

import eval_images as ei
import few_data as fd
import resolution_shift as rs
import train as tr
from test_celeba import CONFIGS, FAST, toy_images
from tsnr.metrics import IMAGE_NAMES

TASK = "demosaic_128"


def fields(n=16):
    return {"train": toy_images(96, 1, n), "val": toy_images(32, 2, n)}


def train(tmp_path, method="T2", *extra, task=TASK):
    cfg = tr.load_config(CONFIGS / f"{task}.yaml", [f"method={method}", *FAST, "operator.noise_std=0.05",
                                                    f"out={tmp_path.as_posix()}", *extra])
    tr.fit(cfg, fields())
    return cfg


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """TSNR y GSNR con dos semillas, y TSNR con menos imágenes."""
    out = tmp_path_factory.mktemp("celeba_runs")
    for seed in (0, 1):
        for method in ("T2", "G"):
            train(out, method, f"train.seed={seed}")
    train(out, "T2", "data.n_train=32")
    return out


def test_report_has_range_null_and_component_errors(runs, tmp_path):
    test = {16: toy_images(40, 9)}
    table, files = ei.write_report(runs, tmp_path, "test", "cpu", fields=test)
    assert [f.name for f in files] == ["tabla_test.md", "tabla_test.yaml"] and all(f.exists() for f in files)
    label = "demosaicing (Bayer) · 16 × 16 · ruido σ = 0.05"
    assert set(table) == {(label, 32), (label, 96)}
    full = table[(label, 96)]
    assert list(full) == ["A⁺y", "GSNR (L₀ de 8 vecinos; p = 0.8; red C = 8, relleno zeros)",
                          "TSNR (red C = 8, relleno zeros)", "Techo de GSNR (L₀ de 8 vecinos; p = 0.8)",
                          "Techo de la ec. 2"]                                          # referencia, métodos, techos
    gsnr, tsnr, top_gsnr, top = (full[k] for k in list(full)[1:])
    # los techos usan la imagen verdadera: acotan a su método, y el de la ec. 2 no tiene error en el espacio nulo
    assert top["rmse_null"][0] < 1e-6 and top["psnr"][0] > max(tsnr["psnr"][0], top_gsnr["psnr"][0])
    assert top_gsnr["psnr"][0] > gsnr["psnr"][0] and top_gsnr["rmse_null"][0] > 1e-3
    assert abs(top["rmse_range"][0] - tsnr["rmse_range"][0]) < 1e-6 and top["n_params"][0] == 0
    assert gsnr["n"] == tsnr["n"] == 2 and tsnr["seeds"] == [0, 1] and full["A⁺y"]["n"] == 1
    for entry in full.values():
        assert set(IMAGE_NAMES) <= set(entry)
        rmse, rng, null = (entry[k][0] for k in ("rmse", "rmse_range", "rmse_null"))
        # por muestra rmse^2 = rango^2 + nulo^2; con las medias sobre el test, casi (no son aditivas)
        assert abs(rmse ** 2 - rng ** 2 - null ** 2) < 0.05 * rmse ** 2 and rng > 0      # hay ruido: rango > 0
    assert list(table[(label, 32)]) == ["A⁺y", *list(full)[2:]]                         # A⁺y y techos, en todos los tamaños
    text = files[0].read_text(encoding="utf-8")
    for column in ("PSNR (dB)", "SSIM", "RMSE", "RMSE rango", "RMSE nulo", "nulo c", "nulo h"):
        assert column in text
    assert "±" in text and "§0.1" in text
    rows = yaml.safe_load(files[1].read_text(encoding="utf-8"))
    assert len(rows) == 8 and all(sum(r["method"] == m for r in rows) == 1 for m in ("B0", "TOP", "TOPG"))
    # las métricas quedan guardadas en cada corrida y se reutilizan
    again, _ = ei.write_report(runs, tmp_path, "test", "cpu", fields={16: None})
    assert again == table


def test_report_with_visual_comparison(runs, tmp_path):
    """Una figura por tarea y tamaño: original, medidas, y cada método con el PSNR y el SSIM de cada imagen."""
    test = {16: toy_images(40, 9)}
    plain, _ = ei.write_report(runs, tmp_path / "sin", "test", "cpu", fields=test)
    table, files = ei.write_report(runs, tmp_path / "con", "test", "cpu", fields=test, figures=3)
    assert table == plain                                                   # dibujar no cambia la tabla
    slug = "demosaicing_bayer_16_x_16_ruido_0_05"
    assert [f.name for f in files[2:]] == [f"comparativa_{slug}_n32_test.png", f"comparativa_{slug}_n96_test.png"]
    assert all(f.exists() and f.stat().st_size > 10_000 for f in files[2:])
    text = files[0].read_text(encoding="utf-8")
    assert "# Comparativa visual" in text and f"](comparativa_{slug}_n96_test.png)" in text
    # lo que se dibuja: los ejemplos guardados en cada corrida, con la semilla más baja de cada método
    x = test[16][:3].float() / 255
    gsnr = next(p for p in sorted(runs.iterdir()) if p.name.startswith("G_") and p.name.endswith("seed0"))
    tsnr = next(p for p in sorted(runs.iterdir()) if p.name.startswith("T2_") and "tr96" in p.name and p.name.endswith("seed0"))
    examples = {"GSNR": ei.run_examples(gsnr, "test", count=3), "TSNR": ei.run_examples(tsnr, "test", count=3)}
    for e in examples.values():
        assert torch.equal(e["x"], x) and e["x_hat"].shape == x.shape
        assert torch.allclose(e["measured"], e["pinv"])                     # mosaico: A⁺y son las propias medidas
        assert torch.equal(e["pinv"], examples["GSNR"]["pinv"])             # mismas medidas para todos los métodos
    columns = ei.comparison_columns(examples)
    assert [(name, scored) for name, _, scored in columns] == [("Original", False), ("Medidas = A⁺y", True),
                                                               ("GSNR", True), ("TSNR", True)]
    # las métricas de la figura son las de la tabla, imagen a imagen
    cfg, model, op, hodge = ei.load_run(tsnr, torch.device("cpu"))
    y = tr.measure(op, x, cfg["operator"]["noise_std"], torch.Generator().manual_seed(0))
    assert torch.allclose(examples["TSNR"]["x_hat"], model(y), atol=1e-6)
    # con las medidas a otra resolución o sin forma de imagen cambian las columnas
    low = {"m": {**examples["TSNR"], "measured": torch.rand(3, 3, 4, 4)}}
    assert [c[0] for c in ei.comparison_columns(low)] == ["Original", "Medidas (4 × 4)", "A⁺y", "m"]
    flat = {"m": {**examples["TSNR"], "measured": torch.zeros(0)}}
    assert [c[0] for c in ei.comparison_columns(flat)] == ["Original", "A⁺y", "m"]
    # pedir más imágenes de las guardadas las vuelve a calcular; sin corridas con ejemplos no hay figuras
    assert ei.run_examples(tsnr, "test", "cpu", test[16], count=5)["x"].shape[0] == 5
    assert ei.comparison_figures(tmp_path / "vacio", tmp_path / "nada") == [] and ei.figures_markdown([]) == ""
    assert ei.slug("desenfoque gaussiano σ=1, corte 0.05 · 64 × 64") == "desenfoque_gaussiano_1_corte_0_05_64_x_64"


def test_evaluate_run_matches_validation(tmp_path):
    cfg = train(tmp_path, "T2")
    run = next(tmp_path.iterdir())
    summary = yaml.safe_load((run / "summary.yaml").read_text(encoding="utf-8"))
    m = ei.evaluate_run(run, "val", device="cpu", fields=fields()["val"])
    assert abs(m["nrmse"] - summary["best_val"]["nrmse"]) < 1e-5 and m["n_params"] == summary["n_params"]
    b0 = ei.evaluate_run(run, "val", "B0", "cpu", fields()["val"])
    assert b0["n_params"] == 0 and abs(b0["nrmse_null"] - 1) < 1e-5
    with pytest.raises(ValueError):
        ei.evaluate_run(run, "val", "G", "cpu", fields()["val"])
    assert ei.is_image_run(run) and ei.task(cfg).startswith("demosaicing (Bayer) · 16 × 16")


def test_task_and_variant_labels():
    label = lambda task, *extra: ei.task(tr.load_config(CONFIGS / f"{task}.yaml", list(extra)))
    assert label("sr4_128") == "super-resolución ×4 · 128 × 128 · ruido σ = 0.001"
    assert label("blur_128", "operator.noise_std=0") == "desenfoque gaussiano σ=1, corte 0.05 · 128 × 128"
    assert label("cs_128").startswith("Hadamard 20% · 128 × 128")
    name = lambda *extra: ei.variant(tr.load_config(CONFIGS / "cs_128.yaml", list(extra)))
    assert name() == "TSNR" and name("method=B1") == "Red de espacio nulo"
    assert name("method=G") == "GSNR (L₀ de 8 vecinos; p = 1)"
    assert ei.variant(tr.load_config(CONFIGS / "cs_128.yaml", ["method=G"]), "TOPG") == "Techo de GSNR (L₀ de 8 vecinos; p = 1)"
    assert ei.variant(tr.load_config(CONFIGS / "cs_128.yaml"), "TOP") == "Techo de la ec. 2"
    assert name("method=G", "graph.neighbors=8", "gsnr.p=0.3") == "GSNR (L₀ de 8 vecinos; p = 0.3)"
    assert ei.variant(tr.load_config(CONFIGS / "cs_128.yaml"), "B0") == "A⁺y"


def test_few_data_grid_uses_nested_subsets_and_the_same_steps():
    config = CONFIGS / "cs_128.yaml"
    jobs = fd.jobs(config, ("G", "T2"), fd.SIZES, (0, 1))
    assert fd.SIZES == (500, 1000, 2000, 5000, 10000) and len(jobs) == 2 * 5 * 2
    cfgs = [tr.load_config(config, j) for j in jobs]
    assert {c["data"]["n_train"] for c in cfgs} == set(fd.SIZES) and {c["method"] for c in cfgs} == {"G", "T2"}
    # mismo presupuesto para todas: los pasos de 50 épocas con 10 000 imágenes
    assert {tr.budget(c, c["data"]["n_train"]) for c in cfgs} == {(50 * 312, 312)}
    assert len(set(fd.run_names(config, jobs))) == len(jobs)
    by_epochs = [tr.load_config(config, j) for j in fd.jobs(config, ("T2",), (500, 10000), by_epochs=True)]
    assert [tr.budget(c, c["data"]["n_train"])[0] for c in by_epochs] == [50 * 15, 50 * 312]
    # subconjuntos anidados: cada tamaño contiene al anterior (misma semilla)
    subsets = [set(tr.train_subset(10000, n, 0).tolist()) for n in fd.SIZES]
    assert all(a < b for a, b in zip(subsets, subsets[1:])) and len(subsets[-1]) == 10000


def test_few_data_curve_and_figure(tmp_path):
    config, sizes = CONFIGS / f"{TASK}.yaml", (32, 96)
    extra = [*FAST, "operator.noise_std=0.05", f"out={tmp_path.as_posix()}", "data.n_pool=96"]
    jobs = fd.jobs(config, ("G", "T2"), sizes, (0,), extra)
    assert len(fd.pending(config, jobs)) == 4
    for job in jobs:
        tr.fit(tr.load_config(config, job), fields())
    assert fd.pending(config, jobs) == []
    train(tmp_path, "B1")                                            # otra corrida de la carpeta: no entra
    rows, files = fd.write_curve(config, jobs, tmp_path / "informe", "test", "cpu", fields={16: toy_images(40, 9)})
    assert [f.name for f in files] == [f"pocos_datos_{TASK}.md", f"pocos_datos_{TASK}.yaml", f"pocos_datos_{TASK}.png"]
    assert files[2].stat().st_size > 5000
    assert {r["method"] for r in rows} == {"B0", "G", "T2", "TOP", "TOPG"}
    lines, reference = fd.curve(rows, "psnr")
    assert {m for m, _ in lines} == {"G", "T2"}
    assert len(reference) == 3 and {"A⁺y", "Techo de la ec. 2"} <= set(reference)        # sin red: líneas horizontales
    assert all([p[0] for p in points] == [32, 96] for points in lines.values())


def test_resolution_shift_reuses_the_weights_on_a_larger_grid(tmp_path):
    train(tmp_path / "runs", "T2", "train.epochs=60", "train.eval_epochs=20", "operator.noise_std=0.0")
    train(tmp_path / "runs", "G", "operator.noise_std=0.0")
    tsnr, gsnr = sorted((tmp_path / "runs").iterdir(), key=lambda p: p.name.startswith("G"))
    images = {16: toy_images(24, 5, 16), 32: toy_images(24, 5, 32)}
    rows, files = rs.write_shift([tsnr, gsnr], 32, tmp_path / "informe", "test", "cpu", fields=images)
    assert [r["where"] for r in rows] == ["nativa", "desplazada", "sin red", "nativa", "desplazada"]
    native, shifted, reference = rows[0], rows[1], rows[2]
    assert (native["size"], shifted["size"], reference["size"]) == (16, 32, 32)
    assert set(IMAGE_NAMES) <= set(shifted["metrics"]) and shifted["metrics"]["residual"] < 0.2
    assert abs(reference["metrics"]["nrmse_null"] - 1) < 1e-5
    # los pesos de 16 x 16 siguen sirviendo a 32 x 32: peor que en su resolución, mejor que no rellenar nada
    assert native["metrics"]["nrmse_null"] < shifted["metrics"]["nrmse_null"] < 0.6
    text = files[0].read_text(encoding="utf-8")
    assert "desplazada" in text and "| 32 |" in text
    with pytest.raises(ValueError):
        rs.shift_rows([tsnr], 20, device="cpu", fields={16: images[16], 20: toy_images(4, 1, 20)})   # 20 no es múltiplo de 8


def test_dense_gsnr_cannot_change_resolution(tmp_path, monkeypatch):
    """La S densa son autovectores de una matriz HW x HW: a otra malla hay que recalcularla, y a 128 no cabe."""
    from tsnr.spectral import imagemodes
    train(tmp_path / "runs", "G")
    run = next((tmp_path / "runs").iterdir())
    monkeypatch.setattr(imagemodes, "MAX_DENSE", 16 * 16)            # como 64 -> 128 con el límite real
    rows = rs.shift_rows([run], 32, device="cpu", fields={16: toy_images(8, 5, 16), 32: toy_images(8, 5, 32)})
    shifted = next(r for r in rows if r["where"] == "desplazada")
    assert "error" in shifted and "GSNR-Chebyshev" in shifted["error"]
    assert "no aplicable" in rs.markdown(rows, 32, "test")

"""TSNR-F (`tsnr.tsnr_f`): las capas fibradas frente a los operadores del repositorio, el gradiente,
el registro del método en `train.py` y el formato de lo que guardan el entrenamiento y la evaluación."""
import numpy as np
import pytest
import torch
import yaml

import entrenar_celeba as ec
import eval_images as ei
import train as tr
from test_celeba import CONFIGS, toy_images
from tsnr import cost as tc
from tsnr.losses import HodgeNullLoss
from tsnr.metrics import IMAGE_NAMES, count_parameters
from tsnr.models import heads
from tsnr.models.unet import UNetLeon
from tsnr.operators.hadamard import fwht
from tsnr.tsnr_f import METHOD, TSNRF, BlurLayer, HadamardLayer, MosaicLayer, SuperResLayer, build_layer, build_tsnrf

TASKS = ("sr4_128", "demosaic_128", "cs_128", "blur_128")
EXACT = ("sr4_128", "demosaic_128", "cs_128")              # con espacio nulo exacto: A x_hat = y
# float64 a 1e-10; en float32 el error de redondeo (1.2e-7) se acumula en las 14 etapas de la transformada
# de Hadamard y en la FFT: lo medido queda por debajo de 1e-5
TOLERANCE = {torch.float64: 1e-10, torch.float32: 1e-4}
# capa, canales de entrada y de salida de la red y resolución de la base a 128 x 128 (resumen del método, §3)
EXPECTED = {"sr4_128": (SuperResLayer, 3, 48, (32, 32)), "demosaic_128": (MosaicLayer, 4, 12, (64, 64)),
            "cs_128": (HadamardLayer, 6, 24, (16, 128)), "blur_128": (BlurLayer, 3, 3, (128, 128))}
SMALL = 64                                                 # el menor lado con base múltiplo de 8 en las cuatro tareas
FAST = ["model.base_channel=8", "train.batch_size=8", "device=cpu", "train.epochs=2", "train.eval_epochs=1",
        "operator.noise_std=0.0"]
precision = pytest.mark.parametrize("dtype", list(TOLERANCE), ids=["float64", "float32"])
every_task = pytest.mark.parametrize("task", TASKS)


def pieces(task, size=128, method=METHOD):
    """Operador del repositorio (el de la configuración de la tarea) y su capa de TSNR-F."""
    cfg = tr.load_config(CONFIGS / f"{task}.yaml", [f"method={method}", f"data.size={size}", "device=cpu"])
    op, hodge, _ = tr.build_operator(cfg, "cpu")
    return cfg, op, hodge, build_layer(op, tr.channels(cfg))


def sample(op, layer, size, dtype, noise=0.0, seed=0, batch=3):
    """Imagen, medidas (con ruido si se pide) y una salida de red aleatoria g."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.rand(batch, 3, size, size, generator=gen, dtype=dtype)
    y = op.measure(x, noise, gen)
    g = torch.randn(batch, layer.out_channels, *layer.net_input(y).shape[-2:], generator=gen, dtype=dtype)
    return x, y, g


def retained(op, residual):
    """La parte de `residual` en las frecuencias que la pseudoinversa truncada del desenfoque retiene."""
    return torch.fft.ifft2(torch.fft.fft2(residual) * op.measured.to(residual.dtype)).real


# --------------------------------------------------------------------------
# Las capas frente a los operadores del repositorio
# --------------------------------------------------------------------------

@every_task
def test_layers_have_the_channels_and_the_base_of_the_method(task):
    cfg, op, _, layer = pieces(task)
    kind, n_in, n_out, base = EXPECTED[task]
    x, y, g = sample(op, layer, 128, torch.float32)
    assert type(layer) is kind and (layer.in_channels, layer.out_channels) == (n_in, n_out)
    assert layer.net_input(y).shape == (3, n_in, *base) and g.shape == (3, n_out, *base)
    assert layer.full(g).shape == layer(y, g).shape == x.shape
    assert list(layer.parameters()) == []                                  # la capa no se entrena
    assert layer.op is op and torch.equal(layer.A(x), op(x)) and torch.equal(layer.A_pinv(y), op.pinv(y))


@every_task
@precision
@pytest.mark.parametrize("size", [128, SMALL])
@pytest.mark.parametrize("noise", [0.0, 0.05])
def test_forward_is_the_general_form(task, dtype, size, noise):
    """forward(y, g) = A^+ y + full(g) - A^+ A full(g), con A y A^+ del repositorio."""
    _, op, _, layer = pieces(task, size)
    _, y, g = sample(op, layer, size, dtype, noise)
    expected = layer.A_pinv(y) + layer.full(g) - layer.A_pinv(layer.A(layer.full(g)))
    out = layer(y, g)
    assert out.dtype == dtype and (out - expected).abs().max() < TOLERANCE[dtype]
    # las dos mitades, una a una: a^+ y_b es A^+ y, y P_f g_b es P_N de la salida de la red
    assert (layer.range_part(y) - op.pinv(y)).abs().max() < TOLERANCE[dtype]
    assert (layer.null_part(g) - op.null_proj(layer.full(g))).abs().max() < TOLERANCE[dtype]


@pytest.mark.parametrize("task", EXACT)
@precision
@pytest.mark.parametrize("noise", [0.0, 0.05])
def test_measurements_are_reproduced_whatever_the_network_says(task, dtype, noise):
    """A x_hat = y para cualquier g (y con ruido también: las medidas se dejan como están)."""
    _, op, _, layer = pieces(task)
    _, y, g = sample(op, layer, 128, dtype, noise)
    for scale in (0.0, 1.0, 100.0):
        assert (layer.A(layer(y, scale * g)) - y).abs().max() < TOLERANCE[dtype] * max(1.0, scale)
    assert layer.A(layer.null_part(g)).abs().max() < TOLERANCE[dtype]      # la salida de la red solo entra en ker A


@precision
@pytest.mark.parametrize("noise", [0.0, 0.05])
def test_blur_is_consistent_only_on_the_retained_frequencies(dtype, noise):
    _, op, _, layer = pieces("blur_128")
    _, y, g = sample(op, layer, 128, dtype, noise)
    residual = layer.A(layer(y, g)) - y
    assert retained(op, residual).abs().max() < TOLERANCE[dtype]
    # fuera de ellas no: A no anula lo que P_N deja pasar, solo lo atenúa por debajo del corte
    assert residual.abs().max() > 1e-3
    assert 0 < op.measured_fraction < 1 and op.rcond == 0.05


def test_superres_fiber_is_the_block():
    _, op, _, layer = pieces("sr4_128")
    x, y, g = sample(op, layer, 128, torch.float64)
    assert layer.net_input(y) is y                                         # las medidas ya están en la base
    assert torch.allclose(y, x.reshape(3, 3, 32, 4, 32, 4).mean(dim=(3, 5)))        # la media del bloque 4 x 4
    assert op(layer.null_part(g)).abs().max() < 1e-12                      # lo que pone la red no tiene media
    assert torch.equal(layer(y, torch.zeros_like(g)), op.pinv(y))          # sin red: la réplica de y en el bloque
    with pytest.raises(ValueError, match="average"):
        build_layer(tr.build_operator(tr.load_config(CONFIGS / "sr4_128.yaml", ["operator.sr_mode=decimate"]), "cpu")[0])


def test_mosaic_fiber_packs_the_four_measured_values():
    """Las medidas llegan como imagen enmascarada (B, 3, H, W): la capa las empaqueta en R, G, G, B."""
    _, op, _, layer = pieces("demosaic_128")
    x, y, g = sample(op, layer, 128, torch.float64)
    assert y.shape == x.shape and layer.measured.tolist() == [0, 5, 6, 11]
    packed = torch.stack([x[:, 0, 0::2, 0::2], x[:, 1, 0::2, 1::2], x[:, 1, 1::2, 0::2], x[:, 2, 1::2, 1::2]], dim=1)
    assert torch.equal(layer.net_input(y), packed)
    out, mask = layer(y, g), op.mask.bool()
    assert torch.equal(out[:, mask], x[:, mask])                           # los 4 medidos, en su sitio
    assert torch.equal(out[:, ~mask], layer.full(g)[:, ~mask])             # los otros 8 los pone la red


def test_hadamard_fiber_is_eight_bands_with_one_character_and_part_of_the_second():
    """m = 3277 = 2048 + 1229: la media de las 8 bandas entera y 1229 coeficientes del segundo carácter."""
    _, op, _, layer = pieces("cs_128")
    x, y, _ = sample(op, layer, 128, torch.float64)
    assert (op.n, op.m) == (16384, 3277) and (layer.bands, layer.size, layer.base) == (8, 2048, (16, 128))
    assert (layer.full_chars, layer.rest, layer.chars) == (1, 1229, 2)
    bands = x.reshape(3, 3, 8, 16, 128)
    u = layer.net_input(y).reshape(3, 3, 2, 16, 128)
    assert torch.allclose(u[:, :, 0], bands.mean(dim=2), atol=1e-12)       # primer carácter: la media de las bandas
    alternating = (bands[:, :, 0::2].sum(dim=2) - bands[:, :, 1::2].sum(dim=2)) / 8
    walsh, seen = fwht(alternating.flatten(-2)), fwht(u[:, :, 1].flatten(-2))
    assert torch.allclose(seen[..., :1229], walsh[..., :1229], atol=1e-9) and seen[..., 1229:].abs().max() < 1e-9
    # otro número de bandas es otra fibra del mismo operador: misma reconstrucción
    g = torch.randn(3, 3, 128, 128, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    for count, chars in ((4, 1), (16, 4)):
        other = HadamardLayer(op, bands=count)
        assert (other.chars, other.in_channels, other.out_channels) == (chars, 3 * chars, 3 * count)
        fiber = g.reshape(3, 3 * count, 128 // count, 128)
        assert (other(y, fiber) - (op.pinv(y) + op.null_proj(g))).abs().max() < 1e-10
    with pytest.raises(ValueError):
        HadamardLayer(op, bands=6)


def test_unknown_operators_have_no_layer():
    from tsnr.operators.kspace import KSpaceMask, random_mask
    with pytest.raises(ValueError, match="KSpaceMask"):
        build_layer(KSpaceMask(random_mask(16, 16, 0.25)))


# --------------------------------------------------------------------------
# La red y el gradiente
# --------------------------------------------------------------------------

@every_task
def test_network_is_the_unet_of_the_repository_with_other_channels(task):
    cfg, op, hodge, layer = pieces(task)
    model = tr.build_net(cfg, op, hodge)
    assert isinstance(model, TSNRF) and type(model.unet) is UNetLeon and type(model.layer) is type(layer)
    first, last = model.unet.dconv_down1[0], model.unet.conv_last
    assert (first.in_channels, first.out_channels, last.out_channels) == (layer.in_channels, 64, layer.out_channels)
    # misma profundidad y mismo ancho que la red de TSNR: solo cambian la primera y la última convolución
    tsnr = tr.build_net(tr._merge(cfg, {"method": "T2"}), op, hodge)
    assert list(model.state_dict()) == list(tsnr.state_dict())
    different = [k for k, v in model.state_dict().items() if v.shape != tsnr.state_dict()[k].shape]
    assert set(different) <= {"unet.dconv_down1.0.weight", "unet.conv_last.weight", "unet.conv_last.bias"}
    assert count_parameters(model) == (count_parameters(tsnr) + 9 * 64 * (layer.in_channels - 3)
                                       + 65 * (layer.out_channels - 6))
    # el ancho sigue siendo un parámetro de configuración
    narrow = tr.build_net(tr._merge(cfg, {"model": {"base_channel": 8}}), op, hodge)
    assert narrow.unet.dconv_down1[0].out_channels == 8


@every_task
@precision
def test_wrapper_is_layer_of_net_and_the_gradient_reaches_the_weights(task, dtype):
    _, op, _, _ = pieces(task, SMALL)
    torch.manual_seed(0)
    model = build_tsnrf(op, 3, base_channel=8).to(dtype)
    layer = model.layer
    x, y, _ = sample(op, layer, SMALL, dtype, noise=0.01)
    out = model(y)
    assert torch.equal(out, layer(y, model.unet(layer.net_input(y)))) and torch.equal(model.backproject(y), layer.net_input(y))
    assert all(name.startswith("unet.") for name, _ in model.named_parameters())
    (out - x).pow(2).mean().backward()
    grads = dict(model.named_parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in grads.values())
    assert all(float(p.grad.abs().sum()) > 0 for name, p in grads.items() if name.endswith("weight"))
    last = grads["unet.conv_last.weight"].grad.abs().sum(dim=(1, 2, 3))
    if task == "demosaic_128":                     # los 4 canales medidos los pone la capa: la red no los toca
        dead = torch.zeros(12, dtype=torch.bool).index_fill(0, layer.measured, True)
        assert bool((last[dead] == 0).all()) and bool((last[~dead] > 0).all())
    else:
        assert bool((last > 0).all())
    if task != "blur_128":                         # y la consistencia sigue ahí con una red de verdad
        assert (op(out) - y).abs().max() < TOLERANCE[dtype]


# --------------------------------------------------------------------------
# Registro en train.py, eval_images.py y entrenar_celeba.py
# --------------------------------------------------------------------------

@every_task
def test_method_is_registered_with_the_protocol_of_tsnr(task):
    ours = tr.load_config(CONFIGS / f"{task}.yaml", [f"method={METHOD}"])
    tsnr = tr.load_config(CONFIGS / f"{task}.yaml", ["method=T2"])
    assert METHOD == "tsnr_f" and {k: v for k, v in ours.items() if k != "method"} == {k: v for k, v in tsnr.items() if k != "method"}
    assert tr.run_name(ours) == tr.run_name(tsnr).replace("T2_", "tsnr_f_", 1)
    assert tr.budget(ours, 10000) == tr.budget(tsnr, 10000) == (50 * 312, 312)
    # la misma pérdida que TSNR, con los mismos pesos
    op, hodge, S = tr.build_operator(ours, "cpu")
    loss, reference = tr.build_loss(ours, op, hodge, S).data, tr.build_loss(tsnr, op, hodge, S).data
    assert S is None and type(loss) is type(reference) is HodgeNullLoss
    assert (loss.weights, loss.weighting) == (reference.weights, reference.weighting)


def test_gsnr_and_tsnr_keep_their_method_lists():
    assert tr.IMAGE_METHODS == ("B1", "T2", "G", "GC") and METHOD not in heads.TRAINED
    assert ec.METHODS == {"G": "GSNR", "T2": "TSNR"} and len(ec.plan()) == 24
    with pytest.raises(ValueError, match="imágenes"):                      # TSNR-F no existe para los campos de CIFAR
        tr.load_config(None, [f"method={METHOD}"])
    for bad in ("operator.type=kspace", "cheb.heads=true", "model.heads=auto"):
        with pytest.raises(ValueError):
            tr.load_config(CONFIGS / "cs_128.yaml", [f"method={METHOD}", bad])
    cfg = tr.load_config(CONFIGS / "cs_128.yaml", [f"method={METHOD}"])
    assert ei.variant(cfg) == "TSNR-F" and ei.ORDER.index("T2") < ei.ORDER.index(METHOD) < ei.ORDER.index("TOPG")


def test_entrenar_celeba_trains_tsnr_f_only_when_asked(tmp_path, capsys):
    assert ec.main(["--dry", "--methods", METHOD, "--out", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "Plan: 12 corridas" in out and out.count("TSNR-F") == 12 and "GSNR" not in out
    assert ec.main(["--dry", "--out", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "Plan: 24 corridas" in out and "TSNR-F" not in out
    job = (0, "cs_128", METHOD)
    assert "method=tsnr_f" in ec.train_command(job, tmp_path) and ec.run_folder(job, tmp_path).name.startswith("tsnr_f_celeba_n128_")
    assert ec.label(job) == "compressed sensing 20 % · TSNR-F · semilla 0"


@every_task
def test_operations_per_reconstruction(task):
    """Una red, A^+ y y un P_N, los dos en forma de fibra (y A^T y para la entrada en el desenfoque)."""
    cfg, op, hodge, _ = pieces(task, SMALL)
    model = tr.build_net(tr._merge(cfg, {"model": {"base_channel": 8}}), op, hodge).eval()
    y = op.measure(toy_images(2, 3, SMALL).float() / 255)
    with torch.no_grad(), tc.count_operations(model, op, hodge) as counts:
        expected = model(y)
    assert {k: v for k, v in counts.items() if v} == {"net": 1, "pinv": 1, "PN": 1, **({"AT": 1} if task == "blur_128" else {})}
    assert all(attr not in vars(obj) for obj, attr, _ in tc._targets(model, op, hodge))
    with torch.no_grad():
        assert torch.equal(model(y), expected)


# --------------------------------------------------------------------------
# Entrenamiento y evaluación: pocos pasos por tarea, y el formato de lo que se guarda
# --------------------------------------------------------------------------

def fields(n=SMALL):
    return {"train": toy_images(32, 1, n), "val": toy_images(16, 2, n)}


def short_config(out, task, method=METHOD, *extra):
    return tr.load_config(CONFIGS / f"{task}.yaml", [f"method={method}", *FAST, f"out={out.as_posix()}", *extra])


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Dos épocas de 4 pasos de TSNR-F en cada tarea, y de TSNR en todas para comparar el formato."""
    out = tmp_path_factory.mktemp("tsnr_f_runs")
    histories = {(task, method): tr.fit(short_config(out, task, method), fields())
                 for task in TASKS for method in (METHOD, "T2")}
    return out, histories


def folder(out, task, method=METHOD):
    return tr.run_dir(tr._merge(short_config(out, task, method), {"data": {"size": SMALL, "n_pool": 32}}))


@every_task
def test_short_training_runs_and_saves_what_tsnr_saves(runs, task):
    out, histories = runs
    history, reference = histories[(task, METHOD)], histories[(task, "T2")]
    assert [h["step"] for h in history] == [4, 8] == [h["step"] for h in reference]
    assert [set(h) for h in history] == [set(h) for h in reference]
    assert all(set(f"val_{k}" for k in IMAGE_NAMES) <= set(h) and np.isfinite(h["val_loss"]) for h in history)
    last = history[-1]
    if task != "blur_128":
        assert last["val_residual"] < 1e-4 and last["val_nrmse_range"] < 1e-4       # A x_hat = y: solo cambia ker A
    assert abs(last["val_rmse"] ** 2 - last["val_rmse_null"] ** 2 - last["val_rmse_range"] ** 2) < 1e-6
    run, other = folder(out, task), folder(out, task, "T2")
    assert run.name.startswith(f"tsnr_f_celeba_n{SMALL}_tr32_w8_zeros_") and run.name.endswith("_seed0")
    files = lambda p: sorted(f.name for f in p.iterdir())
    assert files(run) == files(other) == ["best.pt", "config.yaml", "curves.png", "history.yaml", "summary.yaml"]
    summary, expected = (yaml.safe_load((p / "summary.yaml").read_text(encoding="utf-8")) for p in (run, other))
    assert list(summary) == list(expected) and set(summary["best_val"]) == set(expected["best_val"])
    assert (summary["method"], summary["kind"], summary["n_train"], summary["seed"]) == (METHOD, "celeba", 32, 0)
    assert (summary["steps_budget"], summary["steps_run"]) == (8, 8) and summary["setup_seconds"] >= 0
    assert yaml.safe_load((run / "history.yaml").read_text(encoding="utf-8")) == history
    # el mejor modelo se vuelve a cargar con las piezas de la corrida y da las métricas guardadas
    cfg, model, op, hodge = ei.load_run(run, torch.device("cpu"))
    assert isinstance(model, TSNRF) and cfg["method"] == METHOD and summary["n_params"] == count_parameters(model)
    again = ei.evaluate_run(run, "val", device="cpu", fields=fields()["val"])
    assert abs(again["nrmse"] - summary["best_val"]["nrmse"]) < 1e-5
    assert tr.fit(short_config(out, task), fields(), resume=True) == history            # terminada: se salta


def test_report_puts_tsnr_f_in_the_same_tables_with_the_same_fields(runs, tmp_path):
    out, _ = runs
    table, files = ei.write_report(out, tmp_path, "test", "cpu", fields={SMALL: toy_images(12, 9, SMALL)},
                                   cost=True, cost_batch=2)
    assert len(table) == 4 and [f.name for f in files] == ["tabla_test.md", "tabla_test.yaml"]
    name, reference = "TSNR-F (red C = 8, relleno zeros)", "TSNR (red C = 8, relleno zeros)"
    for methods in table.values():
        assert list(methods) == ["A⁺y", reference, name, "Techo de la ec. 2"]
        assert set(methods[name]) == set(methods[reference]) and set(IMAGE_NAMES) <= set(methods[name])
        assert methods[name]["n"] == 1 and methods[name]["seeds"] == [0] and methods[name]["n_params"][0] > 0
    rows = yaml.safe_load(files[1].read_text(encoding="utf-8"))
    ours, theirs = ([r for r in rows if r["method"] == m] for m in (METHOD, "T2"))
    assert len(ours) == len(theirs) == 4
    for a, b in zip(ours, theirs):                           # mismas métricas y mismos campos de coste, fila a fila
        assert a["task"] == b["task"] and set(a) == set(b)
        assert set(a["metrics"]) == set(b["metrics"]) and set(a["cost"]) == set(b["cost"])
        assert a["cost"]["operations"]["net"] == 1 and a["cost"]["ms_per_image"] >= a["cost"]["layer_ms_per_image"] > 0
        assert a["cost"]["train_steps"] == 8 and a["cost"]["train_seconds"] > 0
    text = files[0].read_text(encoding="utf-8")
    assert "# Coste computacional" in text and text.count(f"| {name} |") == 8          # calidad y coste, por tarea
    for task in TASKS:                                       # y lo que queda guardado en cada corrida
        run = folder(out, task)
        metrics = yaml.safe_load((run / "metrics_test.yaml").read_text(encoding="utf-8"))
        assert set(metrics) == {METHOD, "B0", "TOP"} and all(set(IMAGE_NAMES) <= set(m) for m in metrics.values())
        cost = yaml.safe_load((run / "cost.yaml").read_text(encoding="utf-8"))
        assert all(set(entry) == {"B0", METHOD} for entry in cost.values())


def test_training_fills_the_null_space(tmp_path):
    """Con el mosaico (base de 8 x 8 a 16 x 16) la red rellena los canales que faltan: baja de A^+ y."""
    extra = ["data.size=16", "train.batch_size=16", "train.epochs=40", "train.eval_epochs=10", "train.lr=0.003"]
    data = {"train": toy_images(128, 1), "val": toy_images(48, 2)}
    history = tr.fit(short_config(tmp_path, "demosaic_128", METHOD, *extra), data)
    assert [h["step"] for h in history] == [80, 160, 240, 320]
    assert history[-1]["val_loss"] < 0.5 * history[0]["val_loss"]
    assert history[-1]["val_nrmse_null"] < 0.5                            # A^+ y deja 1.0 en el espacio nulo
    assert history[-1]["val_psnr"] > history[0]["val_psnr"] and history[-1]["val_residual"] < 1e-5

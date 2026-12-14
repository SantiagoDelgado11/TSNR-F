"""CelebA (imágenes, k=0): el loader sobre una carpeta sintética y el entrenador con imágenes."""
import numpy as np
import pytest
import torch
import yaml
from PIL import Image

import train as tr
from tsnr.data import celeba
from tsnr.hodge.scalar import ScalarHodge
from tsnr.metrics import IMAGE_NAMES, count_parameters
from tsnr.operators.blur import GaussianBlur
from tsnr.operators.hadamard import HadamardCS
from tsnr.operators.sampling import PointSampling
from tsnr.operators.superres import Downsampling
from tsnr.spectral.imagemodes import ChannelNullModes

CONFIGS = tr.CONFIGS / "celeba"
TASKS = {"sr4_128": ("sr", 128), "blur_128": ("blur", 128), "demosaic_128": ("mosaic", 128), "cs_128": ("cs", 128)}
N_FILES, SPLIT = 24, {"train": 14, "val": 5, "test": 5}
# Las pruebas usan la S de GSNR con p = 0.8: con el p = 1 de las tareas S^T S = P_N y no quedaría nada
# que distinga a GSNR (techo propio, filtro paso bajo, parte del espacio nulo fuera de S).
FAST = ["model.base_channel=8", "train.batch_size=16", "device=cpu", "data.size=16", "train.epochs=3",
        "train.eval_epochs=1", "gsnr.p=0.8"]


def write_images(folder, names, seed=0, size=(20, 26)):
    """JPEG pequeños con la proporción de CelebA (178 x 218), con una rampa para que el recorte se note."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    w, h = size
    for name in names:
        ramp = np.linspace(0, 255, h)[:, None, None] * np.ones((1, w, 3))
        pixels = np.clip(0.5 * ramp + rng.uniform(0, 128, (1, 1, 3)), 0, 255).astype(np.uint8)
        Image.fromarray(pixels).save(folder / name, quality=95)


def names(count=N_FILES):
    return [f"{i:06d}.jpg" for i in range(1, count + 1)]


@pytest.fixture
def dataset(tmp_path):
    """Distribución oficial en miniatura: img_align_celeba/ y list_eval_partition.txt."""
    root = tmp_path / "celeba"
    write_images(root / "img_align_celeba", names())
    codes = [0] * SPLIT["train"] + [1] * SPLIT["val"] + [2] * SPLIT["test"]
    (root / "list_eval_partition.txt").write_text("".join(f"{n} {c}\n" for n, c in zip(names(), codes)),
                                                  encoding="utf-8")
    return root


def toy_images(count, seed, n=16):
    """Imágenes suaves en uint8: manchas gaussianas de color sobre un fondo."""
    gen = torch.Generator().manual_seed(seed)
    grid = torch.arange(n, dtype=torch.float32)
    out = torch.rand(count, 3, 1, 1, generator=gen).expand(count, 3, n, n).clone() * 0.5
    for _ in range(4):
        cy, cx = (torch.rand(count, 1, 1, 1, generator=gen) * n for _ in range(2))
        width = 1.5 + 3 * torch.rand(count, 1, 1, 1, generator=gen)
        blob = torch.exp(-((grid[:, None] - cy) ** 2 + (grid[None, :] - cx) ** 2) / (2 * width ** 2))
        out = out + 0.5 * torch.rand(count, 3, 1, 1, generator=gen) * blob
    return (out.clamp(0, 1) * 255).round().to(torch.uint8)


def toy():
    return {"train": toy_images(128, 1), "val": toy_images(48, 2)}


def config(tmp_path, task="blur_128", method="T2", *extra):
    return tr.load_config(CONFIGS / f"{task}.yaml", [f"method={method}", *FAST, f"out={tmp_path.as_posix()}", *extra])


# --------------------------------------------------------------------------
# Loader
# --------------------------------------------------------------------------

def test_official_splits_and_shapes(dataset):
    for split, count in SPLIT.items():
        x = celeba.load_celeba(split, 16, root=dataset, download=False)
        assert x.shape == (count, 3, 16, 16) and x.dtype == torch.uint8
        assert [p.name for p in celeba.split_files(dataset, split)] == [
            n for n, s in zip(names(), sum(([k] * v for k, v in SPLIT.items()), [])) if s == split]
    first = celeba.load_celeba("train", 16, 10, root=dataset, download=False)      # las n primeras, en orden
    assert torch.equal(first, celeba.load_celeba("train", 16, root=dataset, download=False)[:10])
    f = celeba.to_float(first)
    assert f.dtype == torch.float32 and 0 <= float(f.min()) and float(f.max()) <= 1 and celeba.to_float(f) is f
    with pytest.raises(ValueError):
        celeba.load_celeba("train", 16, 100, root=dataset, download=False)         # no hay tantas
    for bad in ({"split": "dev"}, {"resize": "pad"}, {"n": 0}):
        with pytest.raises(ValueError):
            celeba.load_celeba(**{"split": "train", "size": 16, "root": dataset, "download": False, **bad})


def test_stretch_is_the_resize_of_gsnr_and_center_crop_keeps_the_aspect(dataset):
    """`stretch` reduce la imagen entera (toda la rampa vertical); el recorte pierde los extremos."""
    stretch = celeba.to_float(celeba.load_celeba("val", 16, root=dataset, download=False))
    crop = celeba.to_float(celeba.load_celeba("val", 16, resize="center_crop", root=dataset, download=False))
    span = lambda x: float((x[:, :, -1] - x[:, :, 0]).mean())
    assert span(stretch) > span(crop) > 0 and not torch.equal(stretch, crop)


def test_cache_is_written_once_and_reused(dataset, monkeypatch):
    a = celeba.load_celeba("test", 16, root=dataset, download=False)
    stored = list((dataset / celeba.CACHE).glob("test_16_stretch_*.npy"))
    assert len(stored) == 1
    monkeypatch.setattr(celeba, "_load_one", lambda *args: pytest.fail("no debía volver a leer los JPEG"))
    assert torch.equal(a, celeba.load_celeba("test", 16, root=dataset, download=False))


def test_other_layouts(tmp_path, monkeypatch):
    # una carpeta por partición, como en GSNR
    folders = tmp_path / "folders"
    for split, count in SPLIT.items():
        write_images(folders / ("valid" if split == "val" else split), names(count), seed=count)
    for split, count in SPLIT.items():
        assert celeba.load_celeba(split, 8, root=folders, download=False).shape == (count, 3, 8, 8)
    only_train = tmp_path / "only_train"
    write_images(only_train / "train", names(3))
    with pytest.raises(FileNotFoundError, match="falta la de 'val'"):
        celeba.load_celeba("val", 8, root=only_train, download=False)
    # la de torchvision (celeba/img_align_celeba) con el csv de Kaggle
    nested = tmp_path / "nested"
    write_images(nested / "celeba" / "img_align_celeba", names(6))
    (nested / "list_eval_partition.csv").write_text(
        "image_id,partition\n" + "".join(f"{n},{c}\n" for n, c in zip(names(6), [0, 0, 0, 1, 2, 2])), encoding="utf-8")
    assert [len(celeba.split_files(nested, s)) for s in celeba.SPLITS] == [3, 1, 2]
    # sin archivo de particiones: los rangos oficiales, solo si están todas las imágenes
    bare = tmp_path / "bare"
    write_images(bare / "img_align_celeba", names(6))
    with pytest.raises(FileNotFoundError, match="list_eval_partition"):
        celeba.split_files(bare, "train")
    monkeypatch.setattr(celeba, "N_OFFICIAL", 6)
    monkeypatch.setattr(celeba, "OFFICIAL", {"train": (0, 3), "val": (3, 4), "test": (4, 6)})
    assert [p.name for p in celeba.split_files(bare, "test")] == names(6)[4:]


def test_official_ranges_are_the_published_ones():
    assert celeba.OFFICIAL == {"train": (0, 162770), "val": (162770, 182637), "test": (182637, 202599)}
    assert [b - a for a, b in celeba.OFFICIAL.values()] == [162770, 19867, 19962]


def test_missing_data_explains_how_to_place_them_by_hand(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError, match="a mano") as error:
        celeba.load_celeba("train", 16, root=tmp_path / "nada", download=False)
    assert "img_align_celeba" in str(error.value) and "list_eval_partition" in str(error.value)

    def quota(root):
        raise RuntimeError("Too many users have viewed or downloaded this file recently")

    monkeypatch.setattr(celeba, "_torchvision_download", quota)
    with pytest.raises(FileNotFoundError, match="a mano") as error:
        celeba.load_celeba("train", 16, root=tmp_path / "vacio")
    text = str(error.value)
    assert "descarga automática" in text and "Too many users" in text and "data.root" in text
    assert str((tmp_path / "vacio").as_posix()) in text.replace("\\", "/")


# --------------------------------------------------------------------------
# Configuración
# --------------------------------------------------------------------------

def test_task_configs_replicate_gsnr():
    """10 000 imágenes, ruido 0.001, grafo de 8 vecinos, S entera (p = 1), UNetLeon C = 64, Adam 1e-3, 50 épocas, lotes de 32."""
    for task, (operator, size) in TASKS.items():
        cfg = tr.load_config(CONFIGS / f"{task}.yaml")
        d, o, t = cfg["data"], cfg["operator"], cfg["train"]
        assert (d["dataset"], d["size"], d["n_pool"], d["resize"]) == ("celeba", size, 10000, "stretch")
        assert o["type"] == operator and o["noise_std"] == 0.001                 # el sigma_noise del código de GSNR
        assert cfg["graph"] == {"neighbors": 8, "boundary": "open"} and cfg["gsnr"]["p"] == 1.0
        assert cfg["model"] == {"base_channel": 64, "padding": "zeros", "input": "adjoint", "heads": "all"}
        assert (t["epochs"], t["batch_size"], t["lr"], t["scheduler"]) == (50, 32, 0.001, "constant")
        assert tr.budget(cfg, 10000) == (50 * 312, 312) and cfg["out"] == "results/celeba"
    sr = tr.load_config(CONFIGS / "sr4_128.yaml")["operator"]
    assert (sr["factor"], sr["sr_mode"]) == (4, "average")
    blur, cs = (tr.load_config(CONFIGS / f"{t}.yaml")["operator"] for t in ("blur_128", "cs_128"))
    assert blur["sigma"] == 1.0 and blur["rcond"] == 0.05 and cs["cs_ratio"] == 0.2


def test_default_config_is_still_the_cifar_fields():
    base = tr.load_config()
    assert base["data"]["dataset"] == "cifar" and base["train"]["epochs"] is None
    assert tr.budget(base, 45000) == (10000, 500) and not tr.is_image(base) and tr.channels(base) == 2


def test_budget_by_epochs():
    cfg = tr.load_config(CONFIGS / "cs_128.yaml", ["train.epochs=4", "train.eval_epochs=2"])
    assert tr.budget(cfg, 1000) == (4 * 31, 62) and tr.budget(cfg, 20) == (4, 2)       # lote mayor que los datos
    every = tr.load_config(CONFIGS / "cs_128.yaml", ["train.eval_epochs=null", "train.eval_every=50"])
    assert tr.budget(every, 1000) == (50 * 31, 50)
    lrs = {tr.learning_rate(tr.load_config(CONFIGS / "cs_128.yaml", ["train.scheduler=cosine"]), s, 100)
           for s in (1, 51, 100)}
    assert len(lrs) == 3 and max(lrs) == 0.001


def test_bad_image_configs_are_rejected():
    for bad in ("operator.type=kspace", "operator.type=points", "method=T1", "method=B3", "data.resize=pad",
                "train.epochs=0", "train.epochs=2.5", "data.dataset=imagenet"):
        with pytest.raises(ValueError):
            tr.load_config(CONFIGS / "cs_128.yaml", [bad])
    with pytest.raises(ValueError):
        tr.load_config(None, ["train.eval_epochs=1"])                                  # sin épocas


def test_run_names_of_image_runs():
    named = lambda task, *extra: tr.run_name(tr.load_config(CONFIGS / f"{task}.yaml", list(extra)))
    assert named("sr4_128") == "T2_celeba_n128_tr10000_w64_zeros_sr4_noise0.001_seed0"
    assert named("cs_128", "data.n_train=500", "operator.noise_std=0").startswith("T2_celeba_n128_tr500_w64_zeros_cs0.2_seed")
    assert "_celebacrop_" in named("blur_128", "data.resize=center_crop")
    assert named("demosaic_128", "method=G").endswith("_mosaic_noise0.001_p1.0_8nn_seed0")
    assert named("demosaic_128", "method=G", "graph.neighbors=4").endswith("_mosaic_noise0.001_p1.0_seed0")
    assert named("demosaic_128", "method=G", "graph.boundary=periodic").endswith("_p1.0_8nn_periodic_seed0")
    assert named("demosaic_128", "graph.neighbors=4") == named("demosaic_128")          # el grafo solo cuenta con S


# --------------------------------------------------------------------------
# Piezas y entrenamiento
# --------------------------------------------------------------------------

def test_build_operator_for_images():
    expected = {"sr4_128": Downsampling, "blur_128": GaussianBlur, "demosaic_128": PointSampling, "cs_128": HadamardCS}
    x = tr.as_signal(toy_images(4, 0))
    for task, op_class in expected.items():
        cfg = tr.load_config(CONFIGS / f"{task}.yaml", ["data.size=16"])
        op, hodge, S = tr.build_operator(cfg, "cpu")
        assert isinstance(op, op_class) and isinstance(hodge, ScalarHodge) and S is None
        assert (hodge.neighbors, hodge.boundary) == (8, "open")
        # la S densa de GSNR, con p < 1 (con el p = 1 de las tareas va sin matrices: más abajo)
        dense = tr.load_config(CONFIGS / f"{task}.yaml", ["data.size=16", "method=G", "gsnr.p=0.8"])
        op, _, S = tr.build_operator(dense, "cpu")
        assert isinstance(S, ChannelNullModes) and 0 < S.rank < 3 * 16 * 16
        assert op(S.project(x)).abs().max() < (0.05 if task == "blur_128" else 1e-5)     # S vive en ker A (hasta el corte)
    _, hodge, S = tr.build_operator(tr.load_config(CONFIGS / "cs_128.yaml", [
        "data.size=16", "method=G", "gsnr.p=0.8", "graph.neighbors=8", "graph.boundary=periodic"]), "cpu")
    assert (hodge.neighbors, hodge.boundary, S.neighbors, S.boundary) == (8, "periodic", 8, "periodic")
    with pytest.raises(ValueError):                                  # 3 no divide a 16
        tr.build_operator(tr.load_config(CONFIGS / "sr4_128.yaml", ["data.size=16", "operator.factor=3"]), "cpu")
    # el límite de la S densa se sube (o se baja) desde la configuración
    with pytest.raises(ValueError, match="gsnr.max_pixels=256"):
        tr.build_operator(tr.load_config(CONFIGS / "sr4_128.yaml", ["data.size=16", "method=G", "gsnr.p=0.8",
                                                                      "gsnr.max_pixels=255"]), "cpu")
    _, _, S = tr.build_operator(tr.load_config(CONFIGS / "sr4_128.yaml", [
        "data.size=16", "method=G", "gsnr.p=0.8", "gsnr.max_pixels=256"]), "cpu")
    assert isinstance(S, ChannelNullModes)
    for bad in ("gsnr.max_pixels=0", "gsnr.max_pixels=2.5", "gsnr.max_pixels=mucho"):
        with pytest.raises(ValueError):
            tr.load_config(CONFIGS / "sr4_128.yaml", [bad])


def test_every_image_method_has_the_same_network():
    """UNetLeon(3, C) con una 1x1 final de 6 canales: dos cabezas (c, h) de 3 canales."""
    counts = set()
    for method in tr.IMAGE_METHODS:
        cfg = tr.load_config(CONFIGS / "cs_128.yaml", ["data.size=16", f"method={method}", "model.base_channel=8"])
        op, hodge, S = tr.build_operator(cfg, "cpu")
        net = tr.build_net(cfg, op, hodge, S)
        assert net.channels == 3 and net.head_modes == ("c", "h") and net.unet.conv_last.out_channels == 6
        counts.add(count_parameters(net))
    assert len(counts) == 1
    full = tr.load_config(CONFIGS / "cs_128.yaml", ["data.size=16"])
    op, hodge, _ = tr.build_operator(full, "cpu")
    # la UNetLeon(3, 64) de GSNR: la de 2 canales (7 782 402) más 576 de la primera convolución y 65 de la
    # última; con 6 salidas en vez de 3, otros 195
    assert count_parameters(tr.build_net(full, op, hodge)) == 7_782_402 + 576 + 65 + 195


def test_load_fields_reads_celeba(dataset):
    cfg = tr.load_config(CONFIGS / "cs_128.yaml", [f"data.root={dataset.as_posix()}", "data.size=16",
                                                  "data.n_pool=12", "data.n_val=4", "data.n_test=null"])
    sizes = {s: tr.load_fields(cfg, s) for s in ("train", "val", "test")}
    assert {s: tuple(x.shape) for s, x in sizes.items()} == {
        "train": (12, 3, 16, 16), "val": (4, 3, 16, 16), "test": (5, 3, 16, 16)}
    assert sizes["train"].dtype == torch.uint8 and tr.as_signal(sizes["train"]).max() <= 1


@pytest.mark.parametrize("task", list(TASKS))
@pytest.mark.parametrize("method", tr.IMAGE_METHODS)
def test_trains_on_images(tmp_path, task, method):
    cfg = config(tmp_path, task, method, "operator.noise_std=0.0")
    history = tr.fit(cfg, toy())
    assert [h["step"] for h in history] == [8, 16, 24]                    # 3 épocas de 128 // 16 lotes
    assert all(set(f"val_{k}" for k in IMAGE_NAMES) <= set(h) for h in history)
    assert all(np.isfinite(h["val_loss"]) for h in history)
    last = history[-1]
    if task != "blur_128":
        assert last["val_residual"] < 1e-4 and last["val_nrmse_range"] < 1e-4     # A x_hat = y: solo cambia ker A
    assert abs(last["val_rmse"] ** 2 - last["val_rmse_null"] ** 2 - last["val_rmse_range"] ** 2) < 1e-6
    run = next(tmp_path.iterdir())
    assert run.name.startswith(f"{method}_celeba_n16_tr128_w8_zeros_")
    assert run.name == tr.run_name(tr._merge(cfg, {"data": {"n_pool": 128}}))
    summary = yaml.safe_load((run / "summary.yaml").read_text(encoding="utf-8"))
    assert summary["steps_budget"] == 24 and summary["n_train"] == 128


def test_image_training_learns_and_resumes(tmp_path):
    """Con el mosaico la red rellena los dos canales que faltan en cada píxel: baja de A^+ y."""
    extra = ["operator.noise_std=0.0", "train.epochs=40", "train.eval_epochs=10", "train.lr=0.003"]
    cfg = config(tmp_path, "demosaic_128", "T2", *extra)
    history = tr.fit(cfg, toy())
    assert [h["step"] for h in history] == [80, 160, 240, 320]
    assert history[-1]["val_loss"] < 0.5 * history[0]["val_loss"]
    assert history[-1]["val_nrmse_null"] < 0.5                            # A^+ y deja 1.0 en el espacio nulo
    assert history[-1]["val_psnr"] > history[0]["val_psnr"]
    again = tr.fit(cfg, toy(), resume=True)                               # ya terminada: se salta
    assert again == history


def test_noise_shows_up_in_the_range_and_not_in_the_null_space(tmp_path):
    """Con ruido en las medidas el error del rango no es cero, y la ec. 2 no lo toca."""
    op, hodge, _ = tr.build_operator(tr.load_config(CONFIGS / "sr4_128.yaml", ["data.size=16"]), "cpu")
    x = toy_images(64, 3)
    clean = tr.evaluate("B0", None, op, hodge, x)
    noisy = tr.evaluate("B0", None, op, hodge, x, noise_std=0.2236)
    assert set(clean) == set(IMAGE_NAMES) and clean["nrmse_range"] < 1e-6 and noisy["nrmse_range"] > 0.05
    assert abs(noisy["nrmse_null"] - clean["nrmse_null"]) < 1e-6 and abs(clean["nrmse_null"] - 1) < 1e-6
    assert noisy["psnr"] < clean["psnr"]


@pytest.mark.parametrize("task", sorted(TASKS))
def test_with_the_whole_s_gsnr_and_tsnr_reach_the_same_reconstructions(task):
    """p = 1, el valor de las tareas: S^T S = P_N. A GSNR no le queda nada del espacio nulo fuera de su
    alcance, es la red de espacio nulo, y TSNR con las dos cabezas iguales da esa misma reconstrucción.
    Por eso la S entera va sin matrices (`FullNullModes`): es la densa con p = 1, sin autodescomponer nada."""
    from tsnr.layer import TSNRLayer
    from tsnr.losses import CoefficientLoss
    from tsnr.spectral.imagemodes import FullNullModes
    cfg = tr.load_config(CONFIGS / f"{task}.yaml", ["method=G", "data.size=16", "operator.noise_std=0", "device=cpu",
                                                    "model.base_channel=8"])
    assert cfg["gsnr"]["p"] == 1.0
    op, hodge, S = tr.build_operator(cfg, "cpu")
    assert isinstance(S, FullNullModes) and S.matrix_free and list(S.buffers()) == [] and S.p_eff == 1.0
    dense = ChannelNullModes(op, (16, 16), 3, 1.0, 8, "open")           # la de GSNR: autovectores de P_N L P_N
    assert S.rank == S.n_null == dense.rank == dense.n_null
    x, g = (toy_images(4, seed).float() / 255 for seed in (3, 4))
    assert (dense.project(g) - op.null_proj(g)).abs().max() < 1e-4 and (S.project(g) - dense.project(g)).abs().max() < 1e-4
    assert (S.adjoint(S(g)) - S.project(g)).abs().max() < 1e-5
    assert torch.allclose(S.energy(S(g)), dense.energy(dense(g)), rtol=1e-4)        # misma energía en otra base
    assert float(CoefficientLoss(S)(g, x)) == pytest.approx(float(CoefficientLoss(dense)(g, x)), rel=1e-4)
    assert float(S.mse(g, x)) == pytest.approx(float(dense.mse(g, x)), rel=1e-4)
    y = op(x)
    # misma red, mismos pesos: la reconstrucción de GSNR no cambia
    torch.manual_seed(0)
    free = tr.build_net(cfg, op, hodge, S)
    torch.manual_seed(0)
    full = tr.build_net(cfg, op, hodge, dense)
    assert list(free.state_dict()) == list(full.state_dict())
    with torch.no_grad():
        assert (free(y) - full(y)).abs().max() < 1e-4
    tsnr = TSNRLayer(op, hodge)(y, {"c": g, "h": g})                     # TSNR con la misma salida en las dos cabezas
    assert (op.pinv(y) + S.project(g) - tsnr).abs().max() < 1e-4
    # con menos modos no: lo que S deja fuera no lo alcanza GSNR, y ahí sí hace falta la matriz
    less = tr.build_operator(tr._merge(cfg, {"gsnr": {"p": 0.5}}), "cpu")[2]
    assert isinstance(less, ChannelNullModes) and less.rank < S.rank
    assert (less.project(g) - op.null_proj(g)).abs().max() > 1e-2


def test_the_whole_s_needs_no_dense_matrix_at_128():
    """A 128 x 128 la S densa pide subir `gsnr.max_pixels` (17 GB de RAM); la entera, nada."""
    from tsnr import cost as tc
    from tsnr.spectral.imagemodes import FullNullModes
    cfg = tr.load_config(CONFIGS / "sr4_128.yaml", ["method=G", "device=cpu", "model.base_channel=8"])
    op, hodge, S = tr.build_operator(cfg, "cpu")
    assert isinstance(S, FullNullModes) and S.rank == 3 * (128 * 128 - 32 * 32)
    with pytest.raises(ValueError, match="max_pixels"):
        tr.build_operator(tr._merge(cfg, {"gsnr": {"p": 0.8}}), "cpu")
    model = tr.build_net(cfg, op, hodge, S)
    assert tc.stored_bytes(model) == tc.stored_bytes(op)                 # no guarda ninguna matriz
    y = op(torch.rand(2, 3, 128, 128))
    with torch.no_grad(), tc.count_operations(model, op, hodge) as counts:
        out = model(y)
    assert counts["STS"] == 0 and counts["PN"] == 1 and (op(out) - y).abs().max() < 1e-5

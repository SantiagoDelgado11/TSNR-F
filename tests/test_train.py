import io

import pytest
import torch
import yaml

import eval as ev
import train as tr
from conftest import SHARP, blob_fields
from tsnr.hodge.projectors import TorusHodge
from tsnr.metrics import NAMES, count_parameters
from tsnr.models.heads import TRAINED
from tsnr.operators.blur import GaussianBlur
from tsnr.operators.hadamard import HadamardCS
from tsnr.operators.kspace import KSpaceMask, random_mask
from tsnr.operators.sampling import PointSampling
from tsnr.operators.superres import Downsampling
from tsnr.spectral.graphmodes import GraphNullModes
from tsnr.spectral.nullmodes import SmoothNullModes

# Las pruebas del entrenador usan el desenfoque: con los campos de juguete se aprende en pocos pasos.
# El operador por defecto (super-resolución) y los demás se prueban en `test_trains_with_every_operator`.
FAST = ["model.base_channel=8", "train.steps=120", "train.eval_every=60", "train.batch_size=16", "device=cpu",
        "operator.type=blur"]


def config(tmp_path, method="T2", *extra):
    return tr.load_config(tr.CONFIGS / f"{method}.yaml", [*FAST, f"out={tmp_path.as_posix()}", *extra])


def toy(mixed=False):
    """Vórtices finos: el desenfoque de GSNR les quita ~11 % de la energía (como a los de CIFAR-10)."""
    return {"train": blob_fields(256, 1, mixed=mixed, width=SHARP), "val": blob_fields(64, 2, mixed=mixed, width=SHARP)}


def test_load_config_inherits_and_overrides():
    base = tr.load_config()
    assert base["method"] == "T2" and base["train"]["steps"] == 10000 and base["train"]["batch_size"] == 32
    # modelo directo y red de GSNR: super-resolución x4, UNetLeon(C=64) con ceros y entrada A^T y, Adam 1e-3
    assert base["model"] == {"base_channel": 64, "padding": "zeros", "input": "adjoint", "heads": "all"}
    o = base["operator"]
    assert (o["type"], o["factor"], o["sr_mode"], o["noise_std"]) == ("sr", 4, "average", 0.0)
    assert (o["sigma"], o["rcond"], o["cs_ratio"], o["fraction"]) == (1.0, 0.05, 0.1, 0.25)
    assert base["train"]["lr"] == 0.001 and base["gsnr"] == {"p": 0.6, "modes": "auto", "graph": "periodic",
                                                                "max_pixels": None}
    cfg = tr.load_config(tr.CONFIGS / "B1.yaml", ["data.kind=coupled", "train.seed=3", "data.n_train=100"])
    assert cfg["method"] == "B1" and cfg["data"]["kind"] == "coupled"
    assert cfg["train"]["seed"] == 3 and cfg["data"]["n_train"] == 100
    assert cfg["train"]["lr"] == base["train"]["lr"]                 # lo demás se hereda
    assert base["data"]["kind"] == "sol"                              # sin efectos colaterales
    for method in TRAINED:
        assert tr.load_config(tr.CONFIGS / f"{method}.yaml")["method"] == method


def test_load_config_rejects_bad_input():
    for bad in ("train.pasos=3", "nada.aqui=1", "method=B2", "method=B0", "data.kind=vortices",
                "operator.type=inpainting", "model.input=y", "operator.noise_std=-0.1", "gsnr.graph=reflect"):
        with pytest.raises((KeyError, ValueError)):
            tr.load_config(None, [bad])


def test_train_subset_depends_only_on_seed():
    assert torch.equal(tr.train_subset(1000, None, 0), torch.arange(1000))
    assert torch.equal(tr.train_subset(1000, 5000, 0), torch.arange(1000))
    a = tr.train_subset(1000, 100, 0)
    assert len(a) == 100 == len(set(a.tolist())) and torch.equal(a, tr.train_subset(1000, 100, 0))
    assert not torch.equal(a, tr.train_subset(1000, 100, 1))


def test_batch_sampler_covers_each_epoch_without_repetition():
    idx = torch.arange(100, 110)
    sampler = tr.BatchSampler(idx, 4, seed=0)
    epoch = torch.cat([sampler.next(), sampler.next()])
    assert len(set(epoch.tolist())) == 8 and set(epoch.tolist()) <= set(idx.tolist())
    assert len(tr.BatchSampler(idx, 64, seed=0).next()) == 10                # lote > datos
    # el estado guardado reproduce la secuencia
    state = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in sampler.state_dict().items()}
    following = [sampler.next() for _ in range(5)]
    other = tr.BatchSampler(idx, 4, seed=99)
    other.load_state_dict(state)
    assert all(torch.equal(a, other.next()) for a in following)


def test_learning_rate_schedule():
    cfg = tr.load_config(None, ["train.steps=100"])
    assert cfg["train"]["scheduler"] == "cosine" and cfg["train"]["patience"] is None
    lrs = [tr.learning_rate(cfg, s) for s in range(1, 101)]
    assert lrs[0] == cfg["train"]["lr"] and all(a > b for a, b in zip(lrs, lrs[1:])) and 0 < lrs[-1] < 1e-6
    assert abs(lrs[50] - 0.5 * cfg["train"]["lr"]) < 1e-9
    const = tr.load_config(None, ["train.scheduler=constant"])
    assert {tr.learning_rate(const, s) for s in (1, 5000, 10000)} == {const["train"]["lr"]}
    with pytest.raises(ValueError):
        tr.learning_rate(tr.load_config(None, ["train.scheduler=lineal"]), 1)


def test_run_name_identifies_the_experiment():
    base = tr.load_config()
    name = tr.run_name(base)
    assert name == "T2_sol_n32_trall_w64_zeros_sr4_seed0"
    variants = ["method=B1", "data.kind=indep", "data.n_train=100", "model.base_channel=32",
                "model.padding=circular", "model.input=pinv", "operator.factor=2", "operator.sr_mode=decimate",
                "operator.noise_std=0.1", "loss.lam=0.01", "train.seed=2", "method=G",
                "operator.type=blur", "operator.type=mosaic", "operator.type=cs", "operator.type=points",
                "operator.type=kspace"]
    names = {tr.run_name(tr.load_config(None, [v])) for v in variants}
    assert len(names) == len(variants) and name not in names
    assert tr.run_name(tr.load_config(tr.CONFIGS / "G.yaml")).endswith("_p0.6_seed0")
    assert tr.run_dir(base).name == name
    named = lambda *extra: tr.run_name(tr.load_config(None, list(extra)))
    # cada operador con sus propias claves; las de otro operador no cambian el nombre
    assert named("operator.sr_mode=decimate").endswith("_sr4dec_seed0")
    assert named("operator.type=blur") == "T2_sol_n32_trall_w64_zeros_blur1.0_rc0.05_seed0"
    assert named("operator.type=blur", "operator.sigma=2.0", "operator.rcond=0.1").endswith("_blur2.0_rc0.1_seed0")
    assert named("operator.type=blur", "operator.noise_std=0.05").endswith("_blur1.0_rc0.05_noise0.05_seed0")
    assert named("operator.type=blur", "model.input=pinv").endswith("_blur1.0_rc0.05_pinvin_seed0")
    assert named("operator.type=mosaic").endswith("_zeros_mosaic_seed0")
    assert named("operator.type=cs").endswith("_cs0.1_seed0")
    assert named("operator.type=points", "operator.mask_seed=3").endswith("_pts0.25_mask3_seed0")
    assert named("operator.fraction=0.5", "operator.mask_seed=3", "operator.sigma=2.0", "operator.rcond=0.2") == name
    # A^T y y A^+ y solo son entradas distintas si A no es una isometría parcial
    for o in ("mosaic", "cs", "points", "kspace"):
        assert named(f"operator.type={o}", "model.input=pinv") == named(f"operator.type={o}")
    assert named("model.input=pinv").endswith("_sr4_pinvin_seed0")
    assert named("operator.sr_mode=decimate", "model.input=pinv").endswith("_sr4dec_seed0")
    # S de GSNR: el borde del grafo solo cuenta con G y fuera de Fourier
    graph = lambda *extra: tr.run_name(tr.load_config(tr.CONFIGS / "G.yaml", ["gsnr.graph=open", *extra]))
    assert graph().endswith("_sr4_p0.6_open_seed0") and "open" not in graph("operator.type=blur")
    # espacio k, el operador original de TSNR
    kspace = named("operator.type=kspace", "model.padding=circular", "model.base_channel=32")
    assert kspace == "T2_sol_n32_trall_w32_circular_f0.25_mask0_seed0"
    assert "_vdmask0_" in named("operator.type=kspace", "operator.mask=variable")
    assert tr.build_mask(tr.load_config(None, ["operator.mask=variable"])).shape == (32, 32)
    with pytest.raises(ValueError):
        tr.build_mask(tr.load_config(None, ["operator.mask=radial"]))


def test_build_operator_for_every_forward_model():
    """Los modelos directos de GSNR (y los dos de TSNR), con la S que le toca a cada uno."""
    expected = {"blur": (GaussianBlur, SmoothNullModes), "kspace": (KSpaceMask, SmoothNullModes),
                "sr": (Downsampling, GraphNullModes), "mosaic": (PointSampling, GraphNullModes),
                "cs": (HadamardCS, GraphNullModes), "points": (PointSampling, GraphNullModes)}
    assert set(expected) == set(tr.OPERATORS)
    x = blob_fields(4, 0)
    for name, (op_class, s_class) in expected.items():
        extra = [f"operator.type={name}", "data.size=16"]
        op, hodge, S = tr.build_operator(tr.load_config(None, extra), "cpu")
        assert isinstance(op, op_class) and S is None and (hodge.H, hodge.W) == (16, 16)
        op, _, S = tr.build_operator(tr.load_config(tr.CONFIGS / "G.yaml", extra), "cpu")
        assert isinstance(S, s_class) and 0 < S.rank < 2 * 16 * 16
        assert op(S.project(x)).abs().max() < (0.05 if name == "blur" else 1e-5)     # S vive en ker A
    blur, _, _ = tr.build_operator(tr.load_config(None, ["operator.type=blur", "operator.sigma=2.0",
                                                         "operator.rcond=0.1"]), "cpu")
    assert (blur.shape, blur.sigma, blur.rcond) == ((32, 32), 2.0, 0.1)
    cs, _, _ = tr.build_operator(tr.load_config(None, ["operator.type=cs"]), "cpu")
    assert cs.m == 102                                               # el 10 % de GSNR
    sr, _, _ = tr.build_operator(tr.load_config(None, ["operator.type=sr", "operator.sr_mode=decimate"]), "cpu")
    assert sr(torch.zeros(1, 2, 32, 32)).shape == (1, 2, 8, 8)
    with pytest.raises(ValueError):                                  # 3 no divide a 32
        tr.build_operator(tr.load_config(None, ["operator.type=sr", "operator.factor=3"]), "cpu")
    with pytest.raises(ValueError):                                  # los modos de Hodge de S solo existen en Fourier
        tr.build_operator(tr.load_config(tr.CONFIGS / "G.yaml", ["operator.type=sr", "gsnr.modes=[c]"]), "cpu")


def test_build_net_is_the_network_of_gsnr():
    """UNetLeon(C=64) con ceros, alimentada con A^T y; la última 1x1 saca las tres cabezas."""
    cfg = tr.load_config()
    op, hodge, _ = tr.build_operator(cfg, "cpu")
    net = tr.build_net(cfg, op, hodge)
    assert count_parameters(net) == 7_782_402 - 130 + 390            # UNetLeon(2, 64) de GSNR con 6 salidas
    assert net.net_input == "adjoint" and net.unet.dconv_down1[0].padding_mode == "zeros"
    y = op(blob_fields(2, 0, n=32))
    assert torch.equal(net.backproject(y), op.adjoint(y))
    other = tr.build_net(tr.load_config(None, ["model.input=pinv", "model.padding=circular"]), op, hodge)
    assert torch.equal(other.backproject(y), op.pinv(y)) and count_parameters(other) == count_parameters(net)


def test_old_runs_keep_their_operator_and_network_input(tmp_path):
    """Una corrida guardada antes del cambio no dice el operador: era espacio k con entrada A^+ y."""
    old = {"method": "T1", "data": {"kind": "sol", "size": 32, "n_train": 100},
           "model": {"base_channel": 32, "padding": "circular"},
           "operator": {"fraction": 0.25, "mask": "uniform", "mask_seed": 0, "noise_std": 0.0}}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(old), encoding="utf-8")
    cfg = tr.read_run_config(tmp_path)
    assert cfg["operator"]["type"] == "kspace" and cfg["model"]["input"] == "pinv"
    assert cfg["model"]["base_channel"] == 32 and cfg["data"]["n_train"] == 100
    assert tr.run_name(cfg) == "T1_sol_n32_tr100_w32_circular_f0.25_mask0_seed0"
    assert isinstance(tr.build_operator(cfg, "cpu")[0], KSpaceMask)
    assert ev.condition(cfg) == "espacio k, uniforme 25%, máscara 0 · red C=32, relleno circular"
    # lo que la corrida sí dice, manda
    new = tr.complete_config({"method": "T2", "operator": {"type": "blur"}, "model": {"input": "adjoint"}})
    assert new["operator"]["type"] == "blur" and new["model"] == tr.load_config()["model"]


def test_conditions_tell_operators_and_networks_apart():
    labels, slugs = set(), set()
    blur = "operator.type=blur"
    variants = ([], [blur], [blur, "operator.sigma=2.0"], [blur, "operator.rcond=0.1"], [blur, "operator.noise_std=0.05"],
                ["operator.noise_std=0.05"], ["model.padding=circular"], ["model.base_channel=32"],
                ["model.input=pinv"], ["operator.sr_mode=decimate"],
                ["operator.type=mosaic"], ["operator.type=cs"], ["operator.type=points"], ["operator.type=kspace"])
    for extra in variants:
        cfg = tr.load_config(None, extra)
        labels.add(ev.condition(cfg))
        slugs.add(ev.condition_slug(cfg))
    assert len(labels) == len(slugs) == len(variants)
    base = tr.load_config()
    assert ev.condition(base) == "super-resolución ×4 · red C=64, relleno zeros"
    assert ev.condition_slug(base) == "sr4_w64_zeros"
    noisy = tr.load_config(None, [blur, "operator.noise_std=0.05", "operator.rcond=0.1"])
    assert ev.condition(noisy) == "desenfoque gaussiano σ=1, corte 0.1, ruido 0.05 · red C=64, relleno zeros"
    assert ev.condition_slug(noisy) == "blur1.0_rc0.1_w64_zeros_noise0.05"
    assert ev.condition(tr.load_config(None, ["operator.type=cs"])).startswith("Hadamard 10%")
    # ni el método ni la semilla ni el tamaño del entrenamiento son condiciones de medida
    same = tr.load_config(tr.CONFIGS / "G.yaml", ["train.seed=2", "data.n_train=100"])
    assert ev.condition(same) == ev.condition(base) and ev.condition_slug(same) == ev.condition_slug(base)


def test_measure_adds_noise_seen_by_the_operator():
    op = KSpaceMask(random_mask(16, 16, 0.25, seed=0))
    x = blob_fields(8, 0)
    assert torch.equal(tr.measure(op, x), op(x))
    g = lambda: torch.Generator().manual_seed(5)
    noisy = tr.measure(op, x, 0.1, g())
    assert torch.equal(noisy, tr.measure(op, x, 0.1, g()))
    err = op.pinv(noisy - op(x))                                     # ruido que pasa la máscara
    assert 0.03 < float(err.pow(2).mean().sqrt()) < 0.07             # ~ 0.1 * sqrt(0.25)


def test_evaluate_b0(tmp_path):
    op, hodge, x = KSpaceMask(random_mask(16, 16, 0.25, seed=0)), TorusHodge(16, 16), blob_fields(64, 2)
    m = tr.evaluate("B0", None, op, hodge, x, batch_size=20)
    assert set(m) == set(NAMES) and abs(m["nrmse_null"] - 1) < 1e-5 and m["residual"] < 1e-5
    noisy = tr.evaluate("B0", None, op, hodge, x, noise_std=0.2)
    assert noisy["nrmse_range"] > 0.05 and noisy == tr.evaluate("B0", None, op, hodge, x, noise_std=0.2)


def test_fit_learns_and_saves(tmp_path):
    cfg = config(tmp_path, "T2", "train.steps=400", "train.eval_every=100", "train.lr=0.003")
    history = tr.fit(cfg, toy())
    assert [h["step"] for h in history] == [100, 200, 300, 400]
    assert history[-1]["val_nrmse_null"] < 0.8                       # B0 deja 1.0 en el espacio nulo
    assert history[-1]["val_loss"] < 0.7 * history[0]["val_loss"]
    # con la SVD truncada A x_hat - y = A P_N (red - x): por debajo del corte, no cero
    assert 1e-4 < history[-1]["val_residual"] < cfg["operator"]["rcond"]
    assert history[0]["lr"] > history[-1]["lr"] > 0                  # coseno
    run = tmp_path / "T2_sol_n16_trall_w8_zeros_blur1.0_rc0.05_seed0"
    assert run.is_dir()
    saved = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    assert saved["method"] == "T2" and saved["data"]["size"] == 16
    assert len(yaml.safe_load((run / "history.yaml").read_text(encoding="utf-8"))) == 4
    assert (run / "curves.png").stat().st_size > 0 and not (run / "last.pt").exists()
    # el resumen apunta al mejor modelo por validación, y best.pt es ese modelo
    summary = yaml.safe_load((run / "summary.yaml").read_text(encoding="utf-8"))
    best = min(history, key=lambda h: h["val_nrmse"])
    assert summary["best_step"] == best["step"] and summary["best_val"]["nrmse"] == best["val_nrmse"]
    assert summary["steps_run"] == 400 and not summary["stopped_early"] and summary["n_train"] == 256
    val = toy()["val"]
    again = ev.evaluate_run(run, device="cpu", fields=val)
    assert abs(again["nrmse"] - best["val_nrmse"]) < 1e-5 and again["n_params"] == summary["n_params"]
    b0 = ev.evaluate_run(run, method="B0", device="cpu", fields=val)
    assert b0["n_params"] == 0 and b0["nrmse"] > again["nrmse"]
    with pytest.raises(ValueError):
        ev.evaluate_run(run, method="B2", device="cpu", fields=val)  # B2 necesita pesos de B1


@pytest.mark.parametrize("method", [m for m in TRAINED if m != "T2"])
def test_every_method_trains(tmp_path, method):
    mixed = method == "G"            # B1, B3 y T1 con datos solenoidales
    cfg = config(tmp_path, method, "gsnr.p=0.5")
    history = tr.fit(cfg, toy(mixed))
    assert len(history) == 2 and all(torch.isfinite(torch.tensor(h["val_loss"])) for h in history)
    assert history[-1]["val_nrmse_null"] < 1.0
    if method == "B1":
        run = next(tmp_path.iterdir())
        b2 = ev.evaluate_run(run, method="B2", device="cpu", fields=toy(mixed)["val"])
        # en datos solenoidales A^+ y ya es solenoidal: B2 no deja parte gradiente
        assert b2["grad_ratio"] < 1e-5 and b2["residual"] < cfg["operator"]["rcond"]
        assert history[-1]["val_grad_ratio"] > 1e-4                  # B1 sin proyectar sí la tiene
    if method in ("B3", "T1"):
        assert history[-1]["val_grad_ratio"] < 1e-5 and history[-1]["val_div"] < 1e-5


@pytest.mark.parametrize("operator", ["sr", "mosaic", "cs", "points", "kspace"])
@pytest.mark.parametrize("method", ["T2", "G"])
def test_trains_with_every_operator(tmp_path, operator, method):
    """La misma receta con los otros modelos directos: aquí ker A es exacto y A x_hat = y."""
    cfg = config(tmp_path, method, f"operator.type={operator}", "gsnr.p=0.5")
    history = tr.fit(cfg, toy(mixed=True))
    assert len(history) == 2 and all(torch.isfinite(torch.tensor(h["val_loss"])) for h in history)
    assert history[-1]["val_residual"] < 1e-4
    run = next(tmp_path.iterdir())
    assert run.name == tr.run_name(tr._merge(cfg, {"data": {"size": 16}})) and tr.operator_tag(cfg["operator"])[0] in run.name
    again = ev.evaluate_run(run, device="cpu", fields=toy(mixed=True)["val"])
    best = min(history, key=lambda h: h["val_nrmse"])
    assert abs(again["nrmse"] - best["val_nrmse"]) < 1e-5            # eval reconstruye el mismo operador y la misma S
    if operator in ("mosaic", "points", "kspace"):                   # en 120 pasos ya mejora a B0 (1.0)
        assert history[-1]["val_nrmse_null"] < 1.0


def test_blur_noise_is_amplified_unless_the_cut_is_raised(tmp_path):
    """Modelo de GSNR y = A x + w: A^+ divide el ruido por los valores singulares que conserva."""
    fields = toy()
    b0 = {}
    for rcond in (0.02, 0.2):
        cfg = config(tmp_path / str(rcond), "T2", f"operator.rcond={rcond}", "operator.noise_std=0.05",
                     "train.steps=20", "train.eval_every=20")
        tr.fit(cfg, fields)
        run = next((tmp_path / str(rcond)).iterdir())
        assert "_noise0.05_" in run.name
        b0[rcond] = ev.evaluate_run(run, method="B0", device="cpu", fields=fields["val"])
    assert b0[0.02]["nrmse_range"] > 3 * b0[0.2]["nrmse_range"] > 0
    assert b0[0.02]["nrmse"] > b0[0.2]["nrmse"]                      # con ruido, medir más frecuencias empeora A^+ y


def test_wiener_baseline_for_the_noisy_blur(tmp_path):
    """Tabla secundaria: desenfoque con ruido, con el filtro de Wiener como línea base lineal."""
    data = toy(mixed=True)
    extra = ("operator.noise_std=0.05", "operator.rcond=0.1", "data.kind=coupled", "train.steps=20",
             "train.eval_every=20")
    tr.fit(config(tmp_path / "blur", "T2", *extra), data)
    tr.fit(config(tmp_path / "sr", "T2", "operator.type=sr", *extra), data)
    run = next((tmp_path / "blur").iterdir())
    w = ev.evaluate_run(run, method="W", device="cpu", fields=data["val"], train_fields=data["train"])
    b0 = ev.evaluate_run(run, method="B0", device="cpu", fields=data["val"])
    assert w["n_params"] == 0 and w["nrmse"] < b0["nrmse"]
    assert w["nrmse_range"] < b0["nrmse_range"]                      # también filtra el ruido de la parte medida
    assert 0.3 < w["nrmse_null"] < 1.0                               # y recupera parte de lo que A^+ descarta
    kinds = ({"coupled": data["val"]}, {"coupled": data["train"]})
    rows = ev.collect(tmp_path / "blur", "val", "cpu", *kinds)
    assert sorted(r["method"] for r in rows) == ["B0", "T2", "W"]
    text = ev.markdown_tables(ev.aggregate(rows), {}, "val")
    assert "ruido 0.05" in text and "NRMSE rango" in text and "| Wiener | — |" in text and "| TSNR | 1 |" in text
    # solo existe para el desenfoque
    assert sorted(r["method"] for r in ev.collect(tmp_path / "sr", "val", "cpu", *kinds)) == ["B0", "T2"]
    with pytest.raises(ValueError):
        ev.evaluate_run(next((tmp_path / "sr").iterdir()), method="W", device="cpu", fields=data["val"],
                        train_fields=data["train"])


def test_fit_with_regularizer_and_noise(tmp_path):
    cfg = config(tmp_path, "T2", "loss.lam=0.1", "loss.tau=0.5", "operator.noise_std=0.05")
    history = tr.fit(cfg, toy(mixed=True))
    assert history[-1]["val_nrmse_range"] > 0                        # el ruido queda en el rango
    assert torch.isfinite(torch.tensor(history[-1]["val_loss"]))


def test_best_model_is_not_the_last_when_validation_gets_worse(tmp_path):
    """Con 16 campos la red memoriza: la validación empeora y best.pt se queda atrás."""
    cfg = config(tmp_path, "B1", "data.n_train=16", "train.steps=600", "train.eval_every=50",
                 "train.lr=0.01", "train.scheduler=constant")
    data = {"train": blob_fields(256, 1, mixed=True), "val": blob_fields(64, 2, mixed=True)}
    history = tr.fit(cfg, data)
    summary = yaml.safe_load((next(tmp_path.iterdir()) / "summary.yaml").read_text(encoding="utf-8"))
    assert summary["n_train"] == 16
    assert summary["best_step"] < history[-1]["step"]
    assert summary["best_val"]["nrmse"] < summary["final_val"]["nrmse"]
    assert summary["best_val"]["nrmse"] == min(h["val_nrmse"] for h in history)


def test_resume_matches_an_uninterrupted_run(tmp_path, monkeypatch):
    args = ("train.steps=180", "train.eval_every=60", "operator.noise_std=0.05")
    straight = tr.fit(config(tmp_path / "a", "T2", *args), toy())

    calls, original = {"n": 0}, tr.evaluate

    def interrupted(*a, **k):
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyboardInterrupt
        return original(*a, **k)

    cfg = config(tmp_path / "b", "T2", *args)
    monkeypatch.setattr(tr, "evaluate", interrupted)
    with pytest.raises(KeyboardInterrupt):
        tr.fit(cfg, toy())
    monkeypatch.setattr(tr, "evaluate", original)
    run = tr.run_dir(tr._merge(cfg, {"data": {"size": 16}}))
    assert (run / "last.pt").exists() and not (run / "summary.yaml").exists()
    assert len(yaml.safe_load((run / "history.yaml").read_text(encoding="utf-8"))) == 2

    resumed = tr.fit(cfg, toy(), resume=True)
    assert [h["step"] for h in resumed] == [60, 120, 180]
    for a, b in zip(straight, resumed):
        for k in ("train_loss", "val_loss", "val_nrmse", "val_nrmse_null", "lr"):
            assert a[k] == pytest.approx(b[k], rel=1e-6), k
    wa = torch.load(next((tmp_path / "a").iterdir()) / "best.pt", weights_only=True)
    wb = torch.load(run / "best.pt", weights_only=True)
    assert all(torch.allclose(wa[k], wb[k], atol=1e-7) for k in wa)
    assert not (run / "last.pt").exists()


def test_resume_skips_finished_runs_and_checks_the_config(tmp_path, capsys, monkeypatch):
    cfg = config(tmp_path, "B1")
    history = tr.fit(cfg, toy())
    monkeypatch.setattr(tr, "build_model", lambda *a, **k: pytest.fail("no debía volver a entrenar"))
    assert tr.fit(cfg, toy(), resume=True) == history
    assert "ya terminada" in capsys.readouterr().out
    with pytest.raises(ValueError):                       # misma carpeta, otra configuración
        tr.fit(config(tmp_path, "B1", "train.lr=0.5"), toy(), resume=True)
    # el p de GSNR no le llega a esta red: una corrida hecha con otro p sigue siendo la misma
    assert tr.fit(config(tmp_path, "B1", "gsnr.p=1.0"), toy(), resume=True) == history
    t2, same = tr.load_config(None, ["gsnr.p=0.8"]), tr.load_config(None, ["gsnr.p=1.0"])
    assert tr._same_experiment(t2, same) and tr.run_name(t2) == tr.run_name(same)
    for extra in (["method=G"], ["method=GC"], ["cheb.heads=true"]):       # a estas sí: S o el corte del filtro
        assert not tr._same_experiment(tr.load_config(None, [*extra, "gsnr.p=0.8"]),
                                       tr.load_config(None, [*extra, "gsnr.p=1.0"]))


def test_progress_bar_counts_steps_and_resumes_where_it_stopped(tmp_path, monkeypatch, capsys):
    # sin terminal (aquí, o con la salida en un log) no hay barra: solo las líneas de validación
    tr.fit(config(tmp_path / "plain", "B1"), toy())
    plain = capsys.readouterr()
    assert "paso 60/120" in plain.out and "paso 120/120" in plain.out and "120/120 [" not in plain.err

    bars, original = [], tr.evaluate

    class Bar(tr.tqdm):                                   # la misma barra, forzada a dibujarse en memoria
        def __init__(self, *args, **kwargs):
            self.text = io.StringIO()
            super().__init__(*args, **{**kwargs, "disable": False, "file": self.text})
            bars.append(self)

    def interrupted(*a, **k):
        if len(bars) == 1 and bars[0].n == 120:
            raise KeyboardInterrupt
        return original(*a, **k)

    monkeypatch.setattr(tr, "tqdm", Bar)
    monkeypatch.setattr(tr, "evaluate", interrupted)
    cfg = config(tmp_path / "bar", "T2", "train.steps=180")
    with pytest.raises(KeyboardInterrupt):
        tr.fit(cfg, toy())
    history = tr.fit(cfg, toy(), resume=True)
    first, second = bars
    assert (first.total, first.initial, first.n) == (180, 0, 120)
    assert (second.total, second.initial, second.n) == (180, 60, 180)       # sigue desde el punto de control
    assert "180/180" in second.text.getvalue() and "T2 sol" in second.text.getvalue()
    best = min(h["val_nrmse"] for h in history)
    assert second.postfix == f"NRMSE val {history[-1]['val_nrmse']:.4f}, mejor {best:.4f}"
    out = capsys.readouterr().out
    assert "paso 180/180" in out and "se reanuda desde el paso 60" in out   # las líneas siguen saliendo


def test_without_resume_starts_from_scratch(tmp_path):
    cfg = config(tmp_path, "B1")
    first = tr.fit(cfg, toy())
    again = tr.fit(cfg, toy())
    assert [h["val_nrmse"] for h in first] == pytest.approx([h["val_nrmse"] for h in again], rel=1e-6)


def test_early_stopping(tmp_path):
    # con tasa 0 la validación no mejora nunca después de la primera evaluación
    cfg = config(tmp_path, "T2", "train.lr=0.0", "train.steps=600", "train.eval_every=50", "train.patience=3")
    history = tr.fit(cfg, toy())
    summary = yaml.safe_load((next(tmp_path.iterdir()) / "summary.yaml").read_text(encoding="utf-8"))
    assert [h["step"] for h in history] == [50, 100, 150, 200]
    assert summary["stopped_early"] and summary["steps_run"] == 200 and summary["best_step"] == 50
    assert summary["steps_budget"] == 600
    # apagada (por defecto): corre todo el presupuesto aunque no mejore
    full = tr.fit(config(tmp_path / "full", "T2", "train.lr=0.0", "train.steps=300", "train.eval_every=50"), toy())
    assert full[-1]["step"] == 300


def test_cuda_falls_back_to_cpu(monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert tr.pick_device("cuda").type == "cpu" and "CUDA no está disponible" in capsys.readouterr().out


@pytest.mark.skipif(not torch.cuda.is_available(), reason="sin CUDA")
def test_fit_on_cuda(tmp_path):
    history = tr.fit(config(tmp_path, "T2", "device=cuda"), toy())
    assert all(torch.isfinite(torch.tensor(h["val_loss"])) for h in history)


@pytest.mark.usefixtures("cifar_data")
def test_load_fields_from_cifar():
    cfg = tr.load_config(None, ["data.kind=indep"])
    x = tr.load_fields(cfg, "val")
    assert x.shape == (5000, 2, 32, 32)
    with pytest.raises(ValueError):
        tr.load_fields(tr.load_config(None, ["data.size=64"]), "val")


def test_report_aggregates_seeds(tmp_path):
    """Tabla final: media ± desviación por semillas, con B0 y B2 derivados."""
    data = toy()
    for method in ("B1", "T1"):
        for seed in (0, 1):
            tr.fit(config(tmp_path / "runs", method, f"train.seed={seed}", "train.steps=60", "train.eval_every=30"),
                   data)
    fields = {"sol": data["val"]}
    rows = ev.collect(tmp_path / "runs", "val", "cpu", fields, {"sol": data["train"]})
    # con el desenfoque entra también W (Wiener); B0 y W, una sola vez
    assert sorted(r["method"] for r in rows) == ["B0"] + ["B1"] * 2 + ["B2"] * 2 + ["T1"] * 2 + ["W"]
    assert all((p / "metrics_val.yaml").exists() for p in (tmp_path / "runs").iterdir())
    assert ev.collect(tmp_path / "runs", "val", "cpu", fields) == rows          # reutiliza lo guardado
    # ... salvo que a lo guardado le falte una métrica (corridas evaluadas antes de añadir PSNR y SSIM)
    old = next((tmp_path / "runs").iterdir()) / "metrics_val.yaml"
    stale = yaml.safe_load(old.read_text(encoding="utf-8"))
    for m in stale.values():
        del m["psnr"], m["ssim"]
    old.write_text(yaml.safe_dump(stale), encoding="utf-8")
    assert ev.collect(tmp_path / "runs", "val", "cpu", fields, {"sol": data["train"]}) == rows
    assert all(set(NAMES) <= set(m) for m in yaml.safe_load(old.read_text(encoding="utf-8")).values())

    table = ev.aggregate(rows)
    (key, methods), = table.items()
    assert key[0] == "sol" and key[2] == 256 and list(methods) == ["B0", "W", "B1", "B2", "T1"]
    assert methods["W"]["n_params"][0] == 0 and "best_step" not in methods["W"]
    # sin ruido el desenfoque no esconde nada: el filtro inverso gana a todo lo demás
    assert methods["W"]["nrmse"][0] < 0.1 * methods["B0"]["nrmse"][0]
    assert methods["W"]["nrmse"][0] < min(methods[m]["nrmse"][0] for m in ("B1", "B2", "T1"))
    # PSNR y SSIM ordenan igual: más es mejor
    for k in ("psnr", "ssim"):
        assert methods["W"][k][0] > max(methods[m][k][0] for m in ("B0", "B1", "B2", "T1"))
    assert methods["W"]["ssim"][0] > 0.99 and 0 < methods["B0"]["ssim"][0] < 1
    b1 = [r["metrics"]["nrmse"] for r in rows if r["method"] == "B1"]
    mean, std = methods["B1"]["nrmse"]
    assert methods["B1"]["n"] == 2 and methods["B1"]["seeds"] == [0, 1]
    assert mean == pytest.approx(sum(b1) / 2) and std == pytest.approx(abs(b1[0] - b1[1]) / 2 ** 0.5)
    assert methods["B0"]["nrmse"][1] == 0 and methods["B0"]["n_params"][0] == 0
    assert methods["T1"]["grad_ratio"][0] < 1e-5 < methods["B1"]["grad_ratio"][0]

    diffs = ev.paired_differences(rows)[key]
    t1 = {r["seed"]: r["metrics"]["nrmse"] for r in rows if r["method"] == "T1"}
    b2 = {r["seed"]: r["metrics"]["nrmse"] for r in rows if r["method"] == "B2"}
    assert diffs["T1 - B2"][0] == pytest.approx(((t1[0] - b2[0]) + (t1[1] - b2[1])) / 2) and diffs["T1 - B2"][2] == 2
    assert "T2 - B1" not in diffs

    _, _, files, versus = ev.write_report(tmp_path / "runs", tmp_path / "informe", "val", "cpu", fields=fields,
                                          train_fields={"sol": data["train"]}, methods=ev.ORDER)
    assert versus == ""                                    # no hay corridas de GSNR ni de TSNR (T2) que comparar
    text = (tmp_path / "informe" / "tabla_val.md").read_text(encoding="utf-8")
    assert "(a) solenoidal" in text and "| B2 | 2 |" in text and "T1 − B2" in text and "±" in text
    assert "| Wiener | — |" in text and "| A⁺y | — |" in text
    assert "| NRMSE | PSNR (dB) | SSIM |" in text
    for title in ("# Resumen de NRMSE", "# Resumen de PSNR (dB)", "# Resumen de SSIM"):
        assert title in text
    b0 = methods["B0"]
    assert f"| A⁺y | — | {b0['nrmse'][0]:.4f} | {b0['psnr'][0]:.2f} | {b0['ssim'][0]:.4f} |" in text
    assert all(f.exists() for f in files)
    # la comparación visual: el original junto a todos los métodos
    assert {f.name for f in files} >= {"curvas_sol.png", "imagenes_sol.png", "comparacion_sol.png",
                                       "ejemplos_sol_rotacional.png"}
    assert ev.mean_std([1.0]) == (1.0, 0.0)


def test_report_compares_gsnr_and_tsnr_by_default(tmp_path):
    """Por defecto el informe enseña GSNR (G) frente a TSNR (T2) y las referencias sin red."""
    data = toy(mixed=True)
    for method in ("B1", "G", "T2"):
        for seed in (0, 1):
            tr.fit(config(tmp_path / "runs", method, "data.kind=coupled", f"train.seed={seed}", "train.steps=60",
                          "train.eval_every=30"), data)
    fields, train = {"coupled": data["val"]}, {"coupled": data["train"]}
    table, diffs, files, versus = ev.write_report(tmp_path / "runs", tmp_path / "informe", "val", "cpu",
                                                  fields=fields, train_fields=train)
    (key, methods), = table.items()
    assert list(methods) == ["B0", "W", "G", "T2"]          # B1 está entrenado, pero no se enseña
    text = (tmp_path / "informe" / "tabla_val.md").read_text(encoding="utf-8")
    assert "| GSNR | 2 |" in text and "| TSNR | 2 |" in text and "| B1 |" not in text and "| B2 |" not in text
    assert list(diffs[key]) == ["T2 - G"] and "TSNR − GSNR" in text and ev.PAIR_TITLE in text
    # la tabla pareada: TSNR menos GSNR, semilla a semilla, en NRMSE, PSNR y SSIM
    rows = [r for r in ev.collect(tmp_path / "runs", "val", "cpu", fields, train) if r["method"] in ("G", "T2")]
    value = lambda m, seed, k: next(r["metrics"][k] for r in rows if (r["method"], r["seed"]) == (m, seed))
    d = [value("T2", s, "psnr") - value("G", s, "psnr") for s in (0, 1)]
    mean, std = ev.mean_std(d)
    assert f"| {mean:+.2f} ± {std:.2f} |" in versus and versus in text and ev.PAIR_NOTE in text
    assert "| NRMSE | PSNR (dB) | SSIM | Semillas | TSNR gana en | IC 95 % de NRMSE | Veredicto |" in versus
    # el veredicto: semillas que gana TSNR, intervalo del 95 % de la diferencia de NRMSE y quién es mejor
    e = [value("T2", s, "nrmse") - value("G", s, "nrmse") for s in (0, 1)]
    wins, half, text_verdict = ev.verdict(e)
    center = ev.mean_std(e)[0]
    assert versus.strip().endswith(f"| 2 | {wins} de 2 | [{center - half:+.4f}, {center + half:+.4f}] | {text_verdict} |")
    assert wins == sum(x < 0 for x in e) and text_verdict in ("TSNR mejor", "GSNR mejor", "no se distinguen")
    # figuras: la imagen recuperada (luminancia y croma), el campo, y su rotacional y divergencia
    assert all(f.exists() for f in files)
    assert {f.name for f in files} == {"tabla_val.md", "curvas_coupled.png", "imagenes_coupled.png",
                                       "comparacion_coupled.png", "ejemplos_coupled_rotacional.png",
                                       "ejemplos_coupled_divergencia.png"}
    # con todos los métodos vuelven B1 y B2
    everything, *_ = ev.write_report(tmp_path / "runs", tmp_path / "todo", "val", "cpu", figures=False,
                                     fields=fields, train_fields=train, methods=ev.ORDER)
    assert list(next(iter(everything.values()))) == ["B0", "W", "G", "B1", "B2", "T2"]


def test_verdict_needs_an_interval_that_excludes_zero():
    """«Mejor» solo cuando el intervalo del 95 % de la diferencia media deja fuera el cero."""
    assert ev.verdict([-0.010, -0.012, -0.011]) == (3, pytest.approx(4.303 * 0.001 / 3 ** 0.5), "TSNR mejor")
    assert ev.verdict([0.010, 0.012, 0.011])[::2] == (0, "GSNR mejor")
    # gana las tres semillas, pero con una dispersión que no deja decidir
    assert ev.verdict([-0.001, -0.020, -0.002])[::2] == (3, "no se distinguen")
    assert ev.verdict([-0.004, 0.003, -0.001, 0.002, 0.000])[::2] == (2, "no se distinguen")
    wins, half, text = ev.verdict([-0.05])
    assert wins == 1 and half == float("inf") and "una sola semilla" in text
    # el semiancho es t_{0.975, n-1} s / sqrt(n): 12.706 con dos semillas, la normal con muchas
    assert ev.half_width(1.0, 2) == pytest.approx(12.706 / 2 ** 0.5)
    assert ev.half_width(1.0, 5) == pytest.approx(2.776 / 5 ** 0.5)
    assert ev.half_width(1.0, 31) == pytest.approx(2.042 / 31 ** 0.5)
    assert ev.half_width(1.0, 100) == pytest.approx(1.960 / 10)
    assert ev.verdict([-1.0, -1.4], names=("A", "B"))[2] == "no se distinguen"       # dos semillas: IC enorme
    assert ev.verdict([-1.0, -1.01], names=("A", "B"))[2] == "A mejor"

"""§7: pesos w_j adaptativos de la pérdida por componente (varianza e incertidumbre homocedástica)."""
import math

import pytest
import torch
import yaml

import train as tr
from conftest import blob_fields
from test_celeba import CONFIGS, FAST, toy, toy_images
from tsnr.hodge.projectors import TorusHodge
from tsnr.hodge.scalar import ScalarHodge
from tsnr.losses import WEIGHTINGS, HodgeNullLoss, component_variances
from tsnr.operators.sampling import PointSampling, bayer_mask, mosaic_mask

N = 16


@pytest.fixture
def image_setup(gen):
    op, hodge = PointSampling(bayer_mask(N, N)), ScalarHodge(N, N)
    x = tr.as_signal(toy_images(16, 3)).double()
    x_hat = op.pinv(op(x)) + 0.3 * op.null_proj(torch.randn(x.shape, generator=gen, dtype=torch.float64))
    return op, hodge, x, x_hat


def test_fixed_weighting_is_the_default_and_the_plain_sum(image_setup):
    op, hodge, x, x_hat = image_setup
    loss = HodgeNullLoss(op, hodge, {"c": 2.0, "h": 0.5})
    comps = loss.components(x_hat, x)
    assert loss.weighting == "fixed" and list(loss.parameters()) == [] and WEIGHTINGS[0] == "fixed"
    assert abs(float(loss(x_hat, x) - 2.0 * comps["c"] - 0.5 * comps["h"])) < 1e-15
    assert loss.effective_weights() == {"c": 2.0, "h": 0.5}
    with pytest.raises(ValueError):
        HodgeNullLoss(op, hodge, weighting="gradnorm")


def test_variance_weighting_makes_each_term_a_relative_error(image_setup):
    """Cada término se divide por la varianza de su componente: todos empiezan pesando lo mismo."""
    op, hodge, x, x_hat = image_setup
    var = component_variances(op, hodge, x)
    assert set(var) == {"c", "h"} and var["h"] > 1.5 * var["c"] > 0   # con Bayer la media pesa más que el detalle
    loss = HodgeNullLoss(op, hodge, weighting="variance")
    with pytest.raises(RuntimeError):
        loss(x_hat, x)                                                 # faltan las varianzas
    loss.set_variances(var)
    comps, mean = loss.components(x_hat, x), 0.5 * (var["c"] + var["h"])
    ref = mean * (comps["c"] / var["c"] + comps["h"] / var["h"])
    assert abs(float(loss(x_hat, x) - ref)) < 1e-6 * float(ref)                # la escala se guarda en float32
    w = loss.effective_weights()
    assert abs(w["c"] - mean / var["c"]) < 1e-6 * w["c"] and abs(w["c"] * var["c"] - w["h"] * var["h"]) < 1e-6 * mean
    # sin corrección (x_hat = A^+ y) el error de cada componente es su varianza: los dos términos pesan igual
    zero = op.pinv(op(x))
    parts = {j: w[j] * float(v) for j, v in loss.components(zero, x).items()}
    assert abs(parts["c"] - parts["h"]) < 1e-6 * parts["c"]
    assert abs(float(loss(zero, x)) - (var["c"] + var["h"])) < 1e-6 * (var["c"] + var["h"])     # misma escala total


def test_variance_weighting_leaves_empty_components_alone(gen):
    """Una componente sin energía en los datos (la gradiente en campos solenoidales) no se puede normalizar."""
    op, hodge = PointSampling(mosaic_mask(N, N)), TorusHodge(N, N)
    x = blob_fields(32, 0).double()
    var = component_variances(op, hodge, x)
    exact = {j: float(hodge.project(j, x).pow(2).mean()) for j in hodge.modes}
    assert exact["g"] < 1e-12 and exact["h"] < 1e-12 and exact["c"] > 0.1      # solenoidal y de media cero
    loss = HodgeNullLoss(op, hodge, weighting="variance")
    loss.set_variances({"g": 0.0, "c": var["c"], "h": 1e-12 * var["c"]})
    assert loss.effective_weights() == {"g": 1.0, "c": 1.0, "h": 1.0}
    loss.set_variances({"g": 0.25 * var["c"], "c": var["c"], "h": 0.0})
    w = loss.effective_weights()
    assert abs(w["g"] - 2.5) < 1e-6 and abs(w["c"] - 0.625) < 1e-6 and w["h"] == 1.0
    with pytest.raises(ValueError):
        loss.set_variances({"g": 0.0, "c": 0.0, "h": 0.0})


def test_uncertainty_weighting_learns_one_log_variance_per_component(image_setup):
    op, hodge, x, x_hat = image_setup
    loss = HodgeNullLoss(op, hodge, weighting="uncertainty").double()
    assert [n for n, _ in loss.named_parameters()] == ["log_var"] and loss.log_var.shape == (2,)
    comps = {j: float(v) for j, v in loss.components(x_hat, x).items()}
    assert abs(float(loss(x_hat, x).detach()) - 0.5 * (comps["c"] + comps["h"])) < 1e-12    # s_j = 0 al empezar
    assert loss.effective_weights() == {"c": 0.5, "h": 0.5}
    loss(x_hat, x).backward()
    assert loss.log_var.grad.abs().min() > 0
    # el mínimo en s_j está en s_j = log L_j: cada término queda en (1 + log L_j) / 2
    with torch.no_grad():
        loss.log_var.copy_(torch.tensor([math.log(comps["c"]), math.log(comps["h"])], dtype=torch.float64))
    loss.log_var.grad = None
    value = loss(x_hat, x)
    value.backward()
    assert loss.log_var.grad.abs().max() < 1e-12
    assert abs(float(value.detach()) - 0.5 * (2 + math.log(comps["c"]) + math.log(comps["h"]))) < 1e-9
    w = loss.effective_weights()
    assert abs(w["c"] * comps["c"] - 0.5) < 1e-9 and abs(w["h"] * comps["h"] - 0.5) < 1e-9   # términos igualados


def config(tmp_path, *extra, method="T2"):
    return tr.load_config(CONFIGS / "demosaic_128.yaml", [f"method={method}", *FAST, "operator.noise_std=0.0",
                                                         f"out={tmp_path.as_posix()}", *extra])


def test_weighting_is_off_by_default_and_named_in_the_run(tmp_path):
    base = tr.load_config()
    assert base["loss"]["weighting"] == "fixed"
    op, hodge, _ = tr.build_operator(base, "cpu")
    assert list(tr.build_loss(base, op, hodge).parameters()) == []
    names = {w: tr.run_name(tr.load_config(None, [f"loss.weighting={w}"])) for w in WEIGHTINGS}
    assert names["fixed"] == tr.run_name(base) and names["variance"].endswith("_wvar_seed0")
    assert names["uncertainty"].endswith("_wunc_seed0")
    for bad in (["loss.weighting=gradnorm"], ["loss.weighting=variance", "method=G"],
                ["loss.weighting=uncertainty", "method=GC"]):
        with pytest.raises(ValueError):
            tr.load_config(None, bad)


@pytest.mark.parametrize("weighting", ["variance", "uncertainty"])
def test_training_with_adaptive_weights(tmp_path, weighting):
    cfg = config(tmp_path, f"loss.weighting={weighting}", "train.epochs=20", "train.eval_epochs=5", "train.lr=0.003")
    history = tr.fit(cfg, toy())
    assert len(history) == 4 and history[-1]["val_nrmse_null"] < history[0]["val_nrmse_null"] < 1.0
    run = next(tmp_path.iterdir())
    assert run.name.endswith({"variance": "_wvar_seed0", "uncertainty": "_wunc_seed0"}[weighting])
    summary = yaml.safe_load((run / "summary.yaml").read_text(encoding="utf-8"))
    w = summary["loss_weights"]
    assert set(w) == {"c", "h"} and all(v > 0 for v in w.values())
    if weighting == "variance":
        var = summary["component_variances"]
        assert w["c"] > w["h"] and abs(w["c"] * var["c"] - w["h"] * var["h"]) < 1e-4 * w["c"] * var["c"]
    else:
        assert w["c"] != 0.5 and w["h"] != 0.5                         # los log sigma^2 se han movido
        assert (run / "curves.png").stat().st_size > 0


def test_fixed_weights_are_reported_too(tmp_path):
    tr.fit(config(tmp_path), toy())
    summary = yaml.safe_load((next(tmp_path.iterdir()) / "summary.yaml").read_text(encoding="utf-8"))
    assert summary["loss_weights"] == {"c": 1.0, "h": 1.0} and "component_variances" not in summary


def test_resume_restores_the_learned_weights(tmp_path, monkeypatch):
    """Los log sigma^2 son estado del entrenamiento: una corrida interrumpida sigue igual que una seguida."""
    args = ("loss.weighting=uncertainty", "train.epochs=9", "train.eval_epochs=3", "train.lr=0.003")
    straight = tr.fit(config(tmp_path / "a", *args), toy())
    calls, original = {"n": 0}, tr.evaluate

    def interrupted(*a, **k):
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyboardInterrupt
        return original(*a, **k)

    monkeypatch.setattr(tr, "evaluate", interrupted)
    with pytest.raises(KeyboardInterrupt):
        tr.fit(config(tmp_path / "b", *args), toy())
    monkeypatch.setattr(tr, "evaluate", original)
    run = next((tmp_path / "b").iterdir())
    saved = torch.load(run / "last.pt", weights_only=False)
    assert "data.log_var" in saved["criterion"] and saved["criterion"]["data.log_var"].abs().max() > 0
    resumed = tr.fit(config(tmp_path / "b", *args), toy(), resume=True)
    assert [h["step"] for h in resumed] == [h["step"] for h in straight]
    for a, b in zip(straight, resumed):
        for k in ("train_loss", "val_loss", "val_nrmse"):
            assert a[k] == pytest.approx(b[k], rel=1e-5, abs=1e-7), k
    weights = lambda path: yaml.safe_load((next(path.iterdir()) / "summary.yaml").read_text(encoding="utf-8"))["loss_weights"]
    assert weights(tmp_path / "a") == pytest.approx(weights(tmp_path / "b"), rel=1e-5)

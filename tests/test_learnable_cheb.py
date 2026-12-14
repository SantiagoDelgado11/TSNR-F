"""§7: coeficientes de Chebyshev aprendibles en h_j(T_j), para GSNR-Chebyshev y para las cabezas de TSNR."""
import pytest
import torch
import yaml

import eval_images as ei
import train as tr
from conftest import blob_fields
from test_celeba import CONFIGS, FAST, toy
from tsnr.losses import FilteredLoss, HodgeNullLoss, NullLoss
from tsnr.metrics import count_parameters
from tsnr.spectral.chebfilter import ChebNullFilter


def config(tmp_path, method="T2", *extra, task="demosaic_128"):
    return tr.load_config(CONFIGS / f"{task}.yaml", [f"method={method}", *FAST, "operator.noise_std=0.0",
                                                     f"out={tmp_path.as_posix()}", *extra])


def parts(cfg):
    op, hodge, S = tr.build_operator(cfg, "cpu")
    return op, hodge, tr.build_net(cfg, op, hodge, S), tr.build_loss(cfg, op, hodge, S)


def test_filters_are_off_by_default(tmp_path):
    base = tr.load_config()
    assert base["cheb"]["heads"] is False and base["cheb"]["learnable"] is False
    op, hodge, net, _ = parts(base)
    assert len(net.layer.filters) == 0 and tr.head_filters(base, op, hodge) is None
    assert tr.filter_responses(net) == {}
    assert tr.run_name(tr.load_config(None, ["cheb.degree=30"])) == tr.run_name(base)     # sin filtros no cuenta
    for bad in (["cheb.heads=true", "method=B1"], ["cheb.heads=true", "method=G"], ["cheb.learnable=true"],
                ["cheb.learnable=true", "method=B1"]):
        with pytest.raises(ValueError):
            tr.load_config(None, bad)


def test_head_filters_of_tsnr(tmp_path):
    """Un filtro por cabeza no armónica: (g, c) con k=1, solo c con k=0; T1 no tiene cabeza g."""
    op, hodge, net, loss = parts(tr.load_config(None, ["cheb.heads=true"]))
    assert sorted(net.layer.filters) == ["c", "g"] and isinstance(loss.data, HodgeNullLoss)
    assert all(isinstance(f, ChebNullFilter) and not f.learnable for f in net.layer.filters.values())
    plain = parts(tr.load_config())[2]
    assert count_parameters(net) == count_parameters(plain)                 # filtros fijos: ni un parámetro más
    _, _, t1, _ = parts(tr.load_config(tr.CONFIGS / "T1.yaml", ["cheb.heads=true"]))
    assert sorted(t1.layer.filters) == ["c"]
    _, _, image, _ = parts(config(tmp_path, "T2", "cheb.heads=true", "cheb.learnable=true", "cheb.degree=12"))
    assert sorted(image.layer.filters) == ["c"] and image.layer.filters["c"].learnable
    names = [n for n, _ in image.named_parameters() if "filters" in n]
    assert names == ["layer.filters.c.coeffs"] and image.layer.filters["c"].coeffs.shape == (13,)
    # con h = 1 la capa es la de la ec. 2: mismo x_hat que sin filtros con los mismos pesos
    op, hodge, _, _ = parts(tr.load_config())
    cfg = tr.load_config(None, ["cheb.heads=true", "cheb.filter=identity", "model.base_channel=8"])
    torch.manual_seed(0)
    with_filters = tr.build_net(cfg, op, hodge)
    torch.manual_seed(0)
    without = tr.build_net(tr.load_config(None, ["model.base_channel=8"]), op, hodge)
    y = op(blob_fields(3, 0, n=32))
    with torch.no_grad():
        assert (with_filters(y) - without(y)).abs().max() < 1e-5


def test_learnable_gsnr_chebyshev_trains_the_filter_with_the_null_space_error(tmp_path):
    fixed = parts(config(tmp_path, "GC"))
    learn = parts(config(tmp_path, "GC", "cheb.learnable=true"))
    assert isinstance(fixed[3].data, FilteredLoss) and isinstance(learn[3].data, NullLoss)
    assert count_parameters(learn[2]) == count_parameters(fixed[2]) + 21      # grado 20: 21 coeficientes
    assert "filter.coeffs" in dict(learn[2].named_parameters())


def test_run_names_tell_filtered_and_learnable_runs_apart():
    named = lambda *extra: tr.run_name(tr.load_config(CONFIGS / "demosaic_128.yaml", ["gsnr.p=0.8", *extra]))
    base = named()
    heads = named("cheb.heads=true")
    learn = named("cheb.heads=true", "cheb.learnable=true", "cheb.filter=identity")
    assert heads.endswith("_hfchebstepp0.8w0.5d20_8nn_seed0") and learn.endswith("_hfchebidd20learn_8nn_seed0")
    assert named("method=GC", "cheb.learnable=true").endswith("_chebstepp0.8w0.5d20learn_8nn_seed0")
    assert len({base, heads, learn, named("cheb.heads=true", "graph.neighbors=4")}) == 4
    label = lambda *extra: ei.variant(tr.load_config(CONFIGS / "demosaic_128.yaml", ["gsnr.p=0.8", *extra]))
    assert label("cheb.heads=true", "cheb.learnable=true", "cheb.filter=identity") == \
        "TSNR (filtro h_j(T) por cabeza: h = 1, grado 20, coeficientes aprendidos)"
    assert label("method=GC") == "GSNR-Chebyshev (L₀ de 8 vecinos; escalón, p = 0.8, grado 20)"
    assert label("method=GC", "cheb.laplacian=identity", "cheb.learnable=true") == \
        "GSNR-Chebyshev (L = I; escalón, p = 0.8, grado 20, coeficientes aprendidos)"


@pytest.mark.parametrize("method, extra", [("T2", ["cheb.heads=true", "cheb.filter=identity"]), ("GC", [])])
def test_training_moves_the_coefficients_and_keeps_the_measurements(tmp_path, method, extra):
    cfg = config(tmp_path, method, "cheb.learnable=true", "cheb.degree=10", "train.epochs=20",
                 "train.eval_epochs=5", "train.lr=0.003", *extra)
    history = tr.fit(cfg, toy())
    assert len(history) == 4 and history[-1]["val_residual"] < 1e-4            # A x_hat = y con cualquier coeficiente
    assert history[-1]["val_nrmse_null"] < history[0]["val_nrmse_null"] < 1.0
    run = next(tmp_path.iterdir())
    summary = yaml.safe_load((run / "summary.yaml").read_text(encoding="utf-8"))
    name = "h_c" if method == "T2" else "h"
    response = summary["cheb_response"][name]
    assert len(response["lambda"]) == len(response["h"]) == 9 and response["lambda"][-1] == 12.0
    op, hodge, _ = tr.build_operator(cfg, "cpu")
    start = tr.filter_responses(tr.build_net(cfg, op, hodge))[name]["h"]
    assert max(abs(a - b) for a, b in zip(start, response["h"])) > 1e-3        # el filtro ha cambiado de forma
    # los coeficientes aprendidos se guardan con el modelo y se recuperan al evaluar
    val = toy()["val"]
    again = ei.evaluate_run(run, "val", device="cpu", fields=val)
    assert abs(again["nrmse"] - summary["best_val"]["nrmse"]) < 1e-5


def test_fixed_filters_are_reported_and_resolution_free(tmp_path):
    """Un filtro (aprendido o no) no guarda nada del tamaño de la imagen: sirve a otra resolución."""
    from test_celeba import toy_images
    cfg = config(tmp_path, "GC", "train.epochs=4", "train.eval_epochs=2")
    tr.fit(cfg, toy())
    run = next(tmp_path.iterdir())
    summary = yaml.safe_load((run / "summary.yaml").read_text(encoding="utf-8"))
    response = summary["cheb_response"]["h"]["h"]
    assert response[0] > 0.95 and response[-1] < 0.5 * response[0]            # paso bajo: el escalón de GSNR
    assert 0 < summary["cheb_response"]["h"]["cutoff"] < 12                   # el corte calibrado queda anotado
    shifted = ei.evaluate_run(run, "test", device="cpu", fields=toy_images(8, 4, 32), size=32)
    assert shifted["residual"] < 1e-4

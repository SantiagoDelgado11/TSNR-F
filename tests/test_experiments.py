"""Tandas de experimentos y cobertura de S con los modelos directos de GSNR."""
import pytest
import torch

import coverage as cov
import experiments as ex
import train as tr
from conftest import SHARP, blob_fields


def test_select_keeps_only_the_chosen_methods():
    jobs = ex.GRIDS["forward"]()
    assert ex.select(jobs) == jobs and ex.select(jobs, limit=5) == jobs[:5]
    pair = ex.select(jobs, ["G", "T2"])                       # solo GSNR y TSNR
    assert len(pair) == 24 and {m for m, _ in pair} == {"G", "T2"}
    assert [j for j in jobs if j[0] in ("G", "T2")] == pair  # mismo orden y mismas condiciones
    assert len(ex.select(ex.GRIDS["blur"](), ["G", "T2"])) == 24 and len(ex.select(jobs, ["G"], 3)) == 3
    with pytest.raises(ValueError):
        ex.select(jobs, ["GSNR"])


def test_more_seeds_extend_the_grid_without_touching_the_first_runs():
    """Con más semillas la rejilla empieza por las mismas corridas y solo añade las nuevas."""
    for name, grid in ex.GRIDS.items():
        base, more = grid(), grid((0, 1, 2, 3, 4))
        assert more[:len(base)] == base and len(more) * 3 == len(base) * 5
        assert {o for _, over in more[len(base):] for o in over if o.startswith("train.seed=")} == {
            "train.seed=3", "train.seed=4"}
    assert len(ex.select(ex.forward_grid(range(5)), ["G", "T2"])) == 40


def test_the_launcher_trains_gsnr_and_tsnr_by_default():
    assert ex.DEFAULT_METHODS == ("G", "T2")
    sizes = {name: len(ex.select(grid(), ex.DEFAULT_METHODS)) for name, grid in ex.GRIDS.items()}
    assert sizes == {"main": 54, "forward": 24, "blur": 24}


def test_grids_cover_the_forward_models_of_gsnr(tmp_path):
    jobs = {name: grid() for name, grid in ex.GRIDS.items()}
    assert {k: len(v) for k, v in jobs.items()} == {"main": 117, "forward": 42, "blur": 42}
    names = {}
    for grid, js in jobs.items():
        cfgs = [ex.job_config(m, o, tmp_path) for m, o in js]              # todas las sustituciones son válidas
        assert all(c["method"] == m for c, (m, _) in zip(cfgs, js))
        names[grid] = [tr.run_name(c) for c in cfgs]
        assert len(set(names[grid])) == len(js)                           # cada corrida en su carpeta
    assert len({n for ns in names.values() for n in ns}) == 117 + 42 + 42
    # la tabla principal es la super-resolución de GSNR con su red; las otras cambian solo el operador
    assert all("_w64_zeros_sr4_" in n for n in names["main"])
    assert set(ex.FORWARD) == {"mosaic", "cs"}
    assert all(("_mosaic_" in n) != ("_cs0.1_" in n) for n in names["forward"])
    # el desenfoque no tiene espacio nulo exacto: solo se lanza con ruido en las medidas
    assert all("_blur1.0_" in n and "_noise0.05_" in n for n in names["blur"])
    assert {t for n in names["blur"] for t in ("rc0.05", "rc0.1") if f"_{t}_" in n} == {"rc0.05", "rc0.1"}
    assert not any("blur" in n for n in names["main"] + names["forward"])
    assert all(float(o.split("=")[1]) > 0 for extra in ex.BLUR.values() for o in extra if "noise_std" in o)
    assert ex.methods_for("sol", "blur") == ["B1", "T2", "G", "T1"] and ex.methods_for("coupled", "forward") == ["B1", "T2", "G"]
    assert ex.methods_for("sol") == ["B1", "T1", "T2", "G", "B3"] and ex.methods_for("coupled") == ["B1", "T1", "T2", "G"]
    assert len(ex.pending(jobs["forward"], tmp_path)) == 42


@pytest.mark.parametrize("operator", ["blur", "sr", "mosaic", "cs", "kspace"])
def test_coverage_curve(operator):
    """C(p): fracción de la energía nula que alcanza S; con p = 1, toda."""
    cfg = tr.load_config(tr.CONFIGS / "G.yaml", [f"operator.type={operator}", "data.size=16", "data.kind=coupled"])
    op, _, _ = tr.build_operator({**cfg, "method": "T2"}, "cpu")
    make_S, what = cov.s_factory(cfg, op.double())
    x = blob_fields(32, 3, mixed=True, width=SHARP).double()
    grid = (0.1, 0.5, 1.0)
    rows, null_fraction = cov.coverage_curve(x, op.double(), make_S, grid)
    assert [r["p"] for r in rows] == list(grid) and 0 < null_fraction < 1
    cover = [r["coverage"] for r in rows]
    assert cover == sorted(cover) and 0 <= cover[0] and abs(cover[-1] - 1) < 1e-9
    assert rows[-1]["nrmse_ceiling"] < 1e-6 and [r["rank"] for r in rows] == sorted(r["rank"] for r in rows)
    assert ("Hodge" in what) == (operator in ("blur", "kspace"))
    if operator == "mosaic":
        # los 4 vecinos de una arista no observada están todos observados: P_N L P_N = 4 P_N,
        # el espectro es un solo autovalor y S es todo el espacio nulo para cualquier p
        assert all(r["p_eff"] == 1 and abs(r["coverage"] - 1) < 1e-9 for r in rows)
    else:
        assert rows[0]["nrmse_ceiling"] > rows[1]["nrmse_ceiling"] > 0 and rows[0]["p_eff"] < 0.2


def test_coverage_of_solenoidal_fields_needs_only_the_curl_modes():
    """En (a) la S de Fourier se queda con los modos rotacionales del espacio nulo."""
    cfg = tr.load_config(tr.CONFIGS / "G.yaml", ["operator.type=blur", "data.size=16", "data.kind=sol"])
    op, _, _ = tr.build_operator({**cfg, "method": "T2"}, "cpu")
    make_S, what = cov.s_factory(cfg, op.double())
    assert what == "modos de Hodge c"
    x = blob_fields(32, 3, width=SHARP).double()
    rows, _ = cov.coverage_curve(x, op.double(), make_S, (1.0,))
    assert abs(rows[0]["coverage"] - 1) < 1e-6 and rows[0]["rank"] == int((op.measured == 0).sum())

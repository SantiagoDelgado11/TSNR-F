"""Plug-and-play de GSNR: el solver, el denoiser y el informe con GSNR y TSNR dentro del algoritmo."""
import pytest
import torch
import yaml
from torch import nn

import eval_images as ei
import pnp_images as pi
import train as tr
from test_celeba import CONFIGS, FAST, toy_images
from tsnr.metrics import norm
from tsnr.operators.blur import GaussianBlur
from tsnr.operators.sampling import PointSampling, bayer_mask
from tsnr.operators.superres import Downsampling
from tsnr.pnp.denoiser import D4Average, DnCNN, load_dncnn
from tsnr.pnp.pgd import operator_norm, pnp_pgd

TASK = "demosaic_128"
identity = lambda x: x


def smooth(x):
    """Denoiser de juguete: mezcla cada píxel con la media de su vecindad 3 x 3."""
    return 0.7 * x + 0.3 * nn.functional.avg_pool2d(x, 3, 1, 1, count_include_pad=False)


def test_operator_norm_is_the_largest_eigenvalue_of_AtA():
    assert operator_norm(PointSampling(bayer_mask(8, 8)), (3, 8, 8)) == pytest.approx(1.0, abs=1e-6)
    assert operator_norm(Downsampling(4, "average"), (3, 16, 16)) == pytest.approx(1 / 16, rel=1e-5)
    assert operator_norm(GaussianBlur((16, 16), 1.0, 0.05), (3, 16, 16)) == pytest.approx(1.0, abs=1e-2)


def test_pgd_without_a_denoiser_is_gradient_descent_on_the_measurements(gen):
    """Con D = identidad: el rango converge a A⁺y y el espacio nulo se queda como estaba."""
    op = Downsampling(4, "average")
    x, x0 = (torch.rand(2, 3, 16, 16, generator=gen, dtype=torch.float64) for _ in range(2))
    y = op(x)
    step = 1.5 / operator_norm(op, (3, 16, 16))
    seen = []
    out = pnp_pgd(op, y, x0, identity, step, iters=60, callback=lambda k, xk: seen.append(k))
    assert seen == list(range(61))                                   # k = 0 es el punto de partida
    assert torch.allclose(op(out), y, atol=1e-9)
    assert torch.allclose(op.null_proj(out), op.null_proj(x0), atol=1e-9)
    with pytest.raises(ValueError):
        pnp_pgd(op, y, x0, identity, step, project=op.null_proj)     # falta la predicción


def test_learned_term_pulls_only_its_subspace_towards_the_prediction(gen):
    """TSNR ata todo el espacio nulo a su predicción; GSNR solo los modos de S, y deja libre el resto."""
    cfg = tr.load_config(CONFIGS / f"{TASK}.yaml", ["method=G", *FAST, "data.size=8"])
    op, hodge, S = tr.build_operator(cfg, "cpu")
    x, x0 = (torch.rand(2, 3, 8, 8, generator=gen) for _ in range(2))
    y, kw = op(x), {"iters": 300, "gamma": 0.1, "laplacian": None}
    tsnr = pnp_pgd(op, y, x0, identity, 1.5, project=op.null_proj, target=op.null_proj(x), **kw)
    assert torch.allclose(tsnr, x, atol=1e-5)                        # A⁺y + n, con n el espacio nulo verdadero
    gsnr = pnp_pgd(op, y, x0, identity, 1.5, project=S.project, target=S.project(x), **kw)
    assert torch.allclose(op(gsnr), y, atol=1e-5) and torch.allclose(S.project(gsnr), S.project(x), atol=1e-5)
    free = lambda v: op.null_proj(v) - S.project(v)                  # la fracción 1 - p que S no cubre
    assert torch.allclose(free(gsnr), free(x0), atol=1e-5) and float(norm(free(x0)).min()) > 0.1


def test_graph_term_is_a_fixed_length_step_along_L_PN_L(gen):
    cfg = tr.load_config(CONFIGS / f"{TASK}.yaml", [*FAST, "data.size=8"])
    op, hodge, _ = tr.build_operator(cfg, "cpu")
    x0 = torch.rand(3, 3, 8, 8, generator=gen)
    b = hodge.laplacian(op.null_proj(hodge.laplacian(x0)))
    out = pnp_pgd(op, op(x0), x0, identity, 1.0, iters=1, laplacian=hodge.laplacian, gamma_graph=0.25)
    assert torch.allclose(norm(out - x0), torch.full((3,), 0.25), atol=1e-5)      # A x0 = y: solo actúa el grafo
    assert torch.allclose(out, x0 - 0.25 * b / norm(b).reshape(-1, 1, 1, 1), atol=1e-6)
    still = pnp_pgd(op, op(x0), x0, identity, 1.0, iters=1, laplacian=hodge.laplacian, gamma_graph=0.0)
    assert torch.equal(still, x0)


def test_dncnn_has_the_layout_of_deepinv_and_loads_local_weights(tmp_path):
    net = DnCNN()
    keys = list(net.state_dict())
    assert keys[:2] == ["in_conv.weight", "in_conv.bias"] and keys[-2:] == ["out_conv.weight", "out_conv.bias"]
    assert len(keys) == 40 and "conv_list.17.bias" in keys           # 20 convoluciones de 64 canales
    assert net.in_conv.weight.shape == (64, 3, 3, 3) and net.out_conv.weight.shape == (3, 64, 3, 3)
    torch.save(net.state_dict(), tmp_path / "pesos.pth")
    loaded = load_dncnn(path=tmp_path / "pesos.pth")
    x = torch.rand(2, 3, 12, 12)
    assert torch.equal(loaded(x), net(x)) and not loaded.training
    assert not any(p.requires_grad for p in loaded.parameters())
    nn.init.zeros_(net.out_conv.weight), nn.init.zeros_(net.out_conv.bias)
    assert torch.equal(net(x), x)                                    # salida residual: x + f(x)
    with pytest.raises(ValueError):
        load_dncnn("otros")


def test_d4_average_makes_a_denoiser_equivariant():
    torch.manual_seed(0)
    plain = nn.Conv2d(3, 3, 3, padding=1)                            # un filtro cualquiera: no es equivariante
    average = D4Average(plain)
    x = torch.rand(2, 3, 10, 14)                                     # no cuadrada: los giros cambian la forma
    with torch.no_grad():
        for move in (lambda v: torch.rot90(v, 1, (-2, -1)), lambda v: v.flip(-1), lambda v: v.flip(-2)):
            assert torch.allclose(average(move(x)), move(average(x)), atol=1e-6)
            assert not torch.allclose(plain(move(x)), move(plain(x)), atol=1e-3)
    assert torch.allclose(D4Average(identity)(x), x, atol=1e-7)


def fields(n=16):
    return {"train": toy_images(96, 1, n), "val": toy_images(32, 2, n)}


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """TSNR, GSNR (dos semillas) y GSNR-Chebyshev sobre el mosaico de juguete."""
    out = tmp_path_factory.mktemp("pnp_runs")
    for method, seed in (("T2", 0), ("G", 0), ("G", 1), ("GC", 0)):
        cfg = tr.load_config(CONFIGS / f"{TASK}.yaml", [f"method={method}", *FAST, "operator.noise_std=0.05",
                                                        f"train.seed={seed}", f"out={out.as_posix()}"])
        tr.fit(cfg, fields())
    return out


def test_report_puts_both_methods_inside_the_same_algorithm(runs, tmp_path):
    test, s = {16: toy_images(12, 9)}, pi.make_settings(images=12, iters=6, denoiser="juguete")
    kw = {"split": "test", "device": "cpu", "denoiser": smooth, "batch": 5, "examples": 3}
    table, files = pi.write_report(runs, tmp_path, s, fields=test, **kw)
    label, slug = "demosaicing (Bayer) · 16 × 16 · ruido σ = 0.05", "demosaicing_bayer_16_x_16_ruido_0_05_n96_test"
    gsnr, tsnr = "GSNR (L₀ de 8 vecinos; p = 0.8; red C = 8, relleno zeros)", "TSNR (red C = 8, relleno zeros)"
    assert list(table) == [(label, 96)]
    full = table[(label, 96)]
    assert list(full) == ["A⁺y", "PnP (sin red)", gsnr, gsnr + " + PnP", tsnr, tsnr + " + PnP"]
    assert full[gsnr]["n"] == full[gsnr + " + PnP"]["n"] == 2 and full[tsnr]["n"] == 1      # GSNR-Chebyshev no entra
    assert [f.name for f in files] == ["pnp_test.md", "pnp_test.yaml", f"pnp_curvas_{slug}.png",
                                       f"pnp_comparativa_{slug}.png"]
    assert all(f.exists() for f in files) and all(f.stat().st_size > 10_000 for f in files[2:])
    # un paso: las mismas medidas y el mismo ruido que eval_images.py sobre esas imágenes
    run = next(p for p in sorted(runs.iterdir()) if p.name.startswith("T2_"))
    assert full[tsnr]["psnr"][0] == pytest.approx(ei.evaluate_run(run, "test", device="cpu", fields=test[16])["psnr"], abs=1e-4)
    assert full[tsnr]["residual"][0] < 1e-5 < full[tsnr + " + PnP"]["residual"][0]          # el denoiser toca el rango
    assert "seconds" in full[tsnr + " + PnP"] and "seconds" in full["PnP (sin red)"] and "seconds" not in full[tsnr]
    # lo guardado en la corrida: la curva empieza en el método en un paso (o en A⁺y, sin red)
    saved = yaml.safe_load((run / "pnp_test.yaml").read_text(encoding="utf-8"))
    assert saved["settings"] == s and set(saved["rows"]) == {"pinv", "plain", "one_step", "iterative"}
    assert len(saved["curves"]["iterative"]) == len(saved["curves"]["plain"]) == 7
    assert saved["curves"]["iterative"][0] == pytest.approx(saved["rows"]["one_step"]["psnr"], abs=1e-3)
    assert saved["curves"]["plain"][0] == pytest.approx(saved["rows"]["pinv"]["psnr"], abs=1e-3)
    assert saved["curves"]["iterative"][-1] == pytest.approx(saved["rows"]["iterative"]["psnr"], abs=1e-3)
    # el PnP sin red no depende de la corrida: todas las de la tarea guardan el mismo
    others = [yaml.safe_load((p / "pnp_test.yaml").read_text(encoding="utf-8")) for p in runs.iterdir()
              if (p / "pnp_test.yaml").exists()]
    assert len(others) == 3 and all(o["rows"]["plain"] == saved["rows"]["plain"] for o in others)
    shown = torch.load(run / "pnp_examples_test.pt", weights_only=True)
    assert set(shown) == {"x", "measured", "pinv", "one_step", "iterative", "plain"}
    assert all(v.shape == (3, 3, 16, 16) for v in shown.values())
    assert torch.equal(shown["x"], test[16][:3].float() / 255)
    text = files[0].read_text(encoding="utf-8")
    assert "Δ PSNR (dB)" in text and f"](pnp_curvas_{slug}.png)" in text and "juguete" in text
    peak = max(saved["curves"]["iterative"])                         # el máximo de la curva, con su iteración
    assert f"| {peak:.2f} (it. {saved['curves']['iterative'].index(peak)}) |" in text
    # lo guardado se reutiliza: sin imágenes ni denoiser sale la misma tabla; con otros parámetros, se recalcula
    again, _ = pi.write_report(runs, tmp_path, s, fields={16: None}, **{**kw, "denoiser": None})
    assert again == table
    assert pi.load_stored(run, pi.make_settings(images=12, iters=7, denoiser="juguete"), "test") is None
    assert pi.load_stored(run, s, "test", examples=4) is None and pi.load_stored(run, s, "test", examples=2) is not None
    with pytest.raises(ValueError):                                  # la partición no tiene tantas imágenes
        pi.write_report(runs, tmp_path, pi.make_settings(images=13, iters=1, denoiser="juguete"), fields=test, **kw)


def test_iterating_matches_the_solver_and_chebyshev_has_no_term(runs):
    """`reconstruct` es `pnp_pgd` desde el método en un paso, con su término y el de grafo."""
    run = next(p for p in sorted(runs.iterdir()) if p.name.startswith("G_") and p.name.endswith("seed0"))
    cfg, model, op, hodge = loaded = ei.load_run(run, torch.device("cpu"))
    images, s = toy_images(4, 9), pi.make_settings(images=4, iters=3, gamma=0.2, gamma_graph=0.05, denoiser="juguete")
    result = pi.reconstruct(loaded, images, s, smooth, "cpu", examples=4)
    x = images.float() / 255
    y = tr.measure(op, x, cfg["operator"]["noise_std"], torch.Generator().manual_seed(0))
    x0, project, target = pi.learned_term(cfg, model, op, y)
    assert torch.allclose(x0, model(y)) and torch.allclose(project(target), target, atol=1e-6)
    expected = pnp_pgd(op, y, x0, smooth, 1.5, 3, project, target, 0.2, hodge.laplacian, 0.05)
    assert torch.allclose(result["examples"]["iterative"], expected, atol=1e-6)
    assert torch.allclose(result["examples"]["plain"], pnp_pgd(op, y, op.pinv(y), smooth, 1.5, 3), atol=1e-6)
    # sin su término ni el de grafo, las mismas iteraciones dan otra cosa: el término actúa
    assert not torch.allclose(expected, pnp_pgd(op, y, x0, smooth, 1.5, 3), atol=1e-4)
    cheb = next(p for p in sorted(runs.iterdir()) if p.name.startswith("GC_"))
    c_cfg, c_model, c_op, _ = ei.load_run(cheb, torch.device("cpu"))
    with pytest.raises(ValueError):
        pi.learned_term(c_cfg, c_model, c_op, y)


def test_settings_follow_the_deblurring_script_of_gsnr():
    assert pi.make_settings() == {"images": 100, "iters": 800, "alpha": 1.5, "gamma": 0.1, "gamma_graph": 0.1,
                                  "denoiser": "dncnn-lipschitz-d4"}
    assert pi.make_settings(weights="plain", equivariant=False)["denoiser"] == "dncnn-plain"

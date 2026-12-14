import pytest
import torch

from conftest import rand_scalar
from tsnr.complex.grid import d1T
from tsnr.hodge.projectors import TorusHodge
from tsnr.metrics import count_parameters, norm
from tsnr.models import heads
from tsnr.operators.blur import GaussianBlur
from tsnr.operators.hadamard import HadamardCS
from tsnr.operators.kspace import KSpaceMask, random_mask
from tsnr.operators.sampling import PointSampling, mosaic_mask
from tsnr.operators.superres import Downsampling
from tsnr.spectral.graphmodes import GraphNullModes
from tsnr.spectral.nullmodes import SmoothNullModes

N = 16


@pytest.fixture
def parts():
    mask = random_mask(N, N, 0.25, seed=0)
    return KSpaceMask(mask).double(), TorusHodge(N, N), SmoothNullModes(mask, 0.3, ("g", "c")).double()


def build(method, parts, base=4):
    op, hodge, S = parts
    torch.manual_seed(0)
    return heads.build_model(method, op, hodge, S, base_channel=base).double()


def fields(gen, B=4):
    return d1T(rand_scalar(gen, N, N, B=B))


def test_all_methods_have_the_same_parameters(parts):
    counts = {m: count_parameters(build(m, parts, base=32)) for m in heads.TRAINED}
    assert len(set(counts.values())) == 1
    # UNetLeon(2, 32) con la última 1x1 de 6 canales: 1 946 626 - 66 + 198
    assert counts["T2"] == 1_946_758
    names = {m: [k for k, _ in build(m, parts).named_parameters()] for m in heads.TRAINED}
    assert all(v == names["T2"] for v in names.values())


@pytest.mark.parametrize("method", heads.TRAINED)
def test_data_consistency(method, parts, gen):
    op, _, _ = parts
    x = fields(gen)
    y = op(x)
    x_hat = build(method, parts)(y)
    assert x_hat.shape == x.shape
    assert (norm(torch.view_as_real(op(x_hat) - y)) / norm(torch.view_as_real(y))).max() < 1e-9
    assert (x_hat - op.pinv(y)).abs().max() > 1e-6          # la red aporta algo al espacio nulo


@pytest.mark.parametrize("method", ["B3", "T1"])
def test_solenoidal_methods_add_no_gradient(method, parts, gen):
    op, hodge, _ = parts
    x_hat = build(method, parts)(op(fields(gen)))
    assert (norm(hodge.project("g", x_hat)) / norm(x_hat)).max() < 1e-9


def test_single_head_is_the_mean_of_the_three_outputs(parts, gen):
    op = parts[0]
    model, y = build("B1", parts), op(fields(gen))
    out = model.head_outputs(y)
    assert set(out) == {"g", "c", "h"} and out["c"].shape == (4, 2, N, N)
    assert torch.allclose(model.single_head(y), (out["g"] + out["c"] + out["h"]) / 3, atol=1e-12)
    assert torch.allclose(model(y), op.pinv(y) + op.null_proj(model.single_head(y)), atol=1e-12)


def test_b2_is_b1_projected_only_at_inference(parts, gen):
    op, hodge, _ = parts
    model, y = build("B1", parts), op(fields(gen))
    assert heads.WEIGHTS_FROM == {"B2": "B1"}
    assert isinstance(heads.build_model("B2", op, hodge), heads.NullSpaceNet)
    b1, b2 = heads.reconstruct("B1", model, op, y), heads.reconstruct("B2", model, op, y)
    g = model.single_head(y)
    sol = hodge.project("c", g) + hodge.project("h", g)
    assert torch.allclose(b2, op.pinv(y) + op.null_proj(sol), atol=1e-12)
    assert (norm(hodge.project("g", b2)) / norm(b2)).max() < 1e-9
    assert (norm(hodge.project("g", b1)) / norm(b1)).min() > 1e-6
    # B3 hace la misma proyección, pero también al entrenar
    b3 = build("B3", parts)
    assert torch.allclose(heads.reconstruct("B3", b3, op, y), b3(y, project=("c", "h")), atol=1e-12)


def test_b0_is_the_backprojection(parts, gen):
    op = parts[0]
    y = op(fields(gen))
    assert torch.equal(heads.reconstruct("B0", None, op, y), op.pinv(y))


def test_gsnr_correction_lives_in_S(parts, gen):
    op, _, S = parts
    model, y = build("G", parts), op(fields(gen))
    x_hat, g = model(y), model.single_head(y)
    corr = x_hat - op.pinv(y)
    assert (S.project(corr) - corr).abs().max() < 1e-9          # corrección dentro de S
    assert (S(x_hat) - S(g)).abs().max() < 1e-9                 # S x_hat = S G


def test_t1_equals_t2_without_the_g_head(parts, gen):
    op, hodge, _ = parts
    t1, t2 = build("T1", parts), build("T2", parts)
    t2.load_state_dict(t1.state_dict())
    y = op(fields(gen))
    diff = t2(y) - t1(y)
    assert (diff - op.null_proj(hodge.project("g", t2.head_outputs(y)["g"]))).abs().max() < 1e-9


# --------------------------------------------------------------------------
# Modelo directo y red de GSNR
# --------------------------------------------------------------------------

RCOND = 0.05
GSNR_OPERATORS = {
    "blur": lambda: GaussianBlur((N, N), 1.0, RCOND),
    "sr": lambda: Downsampling(4),
    "mosaic": lambda: PointSampling(mosaic_mask(N, N)),
    "cs": lambda: HadamardCS((N, N), 0.1),
}


def gsnr_parts(name):
    """Las redes de estas pruebas usan 8 canales: con 4 y esta semilla la última capa nace muerta."""
    op = GSNR_OPERATORS[name]().double()
    if name == "blur":
        S = SmoothNullModes(op.measured, 0.3, ("g", "c")).double()
    else:
        S = GraphNullModes(op, (N, N), 0.3, dtype=torch.float64)
    return op, TorusHodge(N, N), S


def test_defaults_are_the_network_of_gsnr(parts):
    """UNetLeon(C=64) con ceros y entrada A^T y; solo cambia la última 1x1 (6 salidas en vez de 2)."""
    op, hodge, _ = parts
    model = heads.build_model("T2", op, hodge)
    assert count_parameters(model) == 7_782_402 - 130 + 390
    assert model.net_input == "adjoint" and heads.INPUTS == ("adjoint", "pinv")
    assert model.unet.dconv_down1[0].padding_mode == "zeros" and model.unet.conv_last.out_channels == 6
    with pytest.raises(ValueError):
        heads.build_model("T2", op, hodge, net_input="y")


def test_the_network_sees_the_backprojection_of_gsnr(gen):
    """x0 = A^T y, como `spc_h.A_adjoint(y)` en GSNR; con `net_input="pinv"`, A^+ y."""
    x = fields(gen)
    for name in GSNR_OPERATORS:
        op, hodge, _ = gsnr_parts(name)
        y = op(x)
        torch.manual_seed(0)
        adjoint = heads.build_model("T2", op, hodge, base_channel=8).double()
        torch.manual_seed(0)
        pinv = heads.build_model("T2", op, hodge, base_channel=8, net_input="pinv").double()
        assert torch.equal(adjoint.backproject(y), op.adjoint(y)) and torch.equal(pinv.backproject(y), op.pinv(y))
        assert adjoint.backproject(y).shape == x.shape              # la red siempre ve un campo (B, 2, H, W)
        same_input = (op.adjoint(y) - op.pinv(y)).abs().max() < 1e-12
        assert same_input == (name in ("mosaic", "cs"))             # A A^T = I: las dos entradas coinciden
        assert ((adjoint(y) - pinv(y)).abs().max() < 1e-12) == same_input
    sr = GSNR_OPERATORS["sr"]().double()
    y = sr(x)
    assert (sr.pinv(y) - 16 * sr.adjoint(y)).abs().max() < 1e-12    # en SR difieren en s^2


@pytest.mark.parametrize("name", list(GSNR_OPERATORS))
@pytest.mark.parametrize("method", heads.TRAINED)
def test_data_consistency_with_the_operators_of_gsnr(name, method, gen):
    """x_hat = A^+ y + (algo en ker A): la parte medida no la toca ninguna red."""
    op, hodge, S = gsnr_parts(name)
    torch.manual_seed(0)
    model = heads.build_model(method, op, hodge, S, base_channel=8).double()
    x = fields(gen)
    y = op(x)
    x_hat = model(y)
    corr = x_hat - op.pinv(y)
    assert x_hat.shape == x.shape and corr.abs().max() > 1e-6
    assert (op.null_proj(corr) - corr).abs().max() < 1e-9           # la corrección está en ker A
    assert (x_hat - op.null_proj(x_hat) - op.pinv(y)).abs().max() < 1e-9
    if name == "blur":
        # SVD truncada: A x_hat - y = A P_N (corrección - x), por debajo del corte
        gap = op(x_hat) - y
        assert (gap - op(corr - op.null_proj(x))).abs().max() < 1e-9
        assert (norm(gap) < RCOND * norm(corr - op.null_proj(x))).all()
    else:
        assert (norm(op(x_hat) - y) / norm(y)).max() < 1e-9         # A x_hat = y


@pytest.mark.parametrize("name", list(GSNR_OPERATORS))
def test_gsnr_correction_lives_in_S_for_every_operator(name, gen):
    op, hodge, S = gsnr_parts(name)
    torch.manual_seed(0)
    model = heads.build_model("G", op, hodge, S, base_channel=8).double()
    y = op(fields(gen))
    x_hat, g = model(y), model.single_head(y)
    corr = x_hat - op.pinv(y)
    assert (S.project(corr) - corr).abs().max() < 1e-9 and (S(x_hat) - S(g)).abs().max() < 1e-9


@pytest.mark.parametrize("method", ["B3", "T1"])
def test_solenoidal_methods_under_blur_add_no_gradient(method, gen):
    """El desenfoque conmuta con Hodge: de medidas solenoidales sale un campo solenoidal."""
    op, hodge, S = gsnr_parts("blur")
    torch.manual_seed(0)
    x_hat = heads.build_model(method, op, hodge, S, base_channel=8).double()(op(fields(gen)))
    assert (norm(hodge.project("g", x_hat)) / norm(x_hat)).max() < 1e-9


def test_build_model_errors(parts):
    op, hodge, _ = parts
    for method in ("B0", "X9"):
        with pytest.raises(ValueError):
            heads.build_model(method, op, hodge)
    with pytest.raises(ValueError):
        heads.build_model("G", op, hodge)                       # falta S
    with pytest.raises(ValueError):
        heads.NullSpaceNet(op, None, project=("c",))

import numpy as np
import pytest
import torch

from conftest import TOL, rand_field
from oracle import tsnr_toy
from tsnr.hodge.projectors import TorusHodge
from tsnr.losses import CoefficientLoss, HodgeNullLoss, SmoothReg, TotalLoss
from tsnr.operators.kspace import KSpaceMask, random_mask
from tsnr.spectral.nullmodes import SmoothNullModes

WEIGHTS = [None, {"g": 2.0, "c": 0.5, "h": 1.0}, {"c": 1.0}]


@pytest.fixture
def setup(shape):
    mask = random_mask(*shape, fraction=0.25, seed=5)
    return mask, KSpaceMask(mask).double(), TorusHodge(*shape)


def flat(u):
    return u.reshape(u.shape[0], -1).numpy()


@pytest.mark.parametrize("weights", WEIGHTS, ids=["unos", "distintos", "solo_c"])
def test_hodge_null_loss_matches_oracle(shape, gen, setup, weights):
    mask, op, hodge = setup
    x_hat, x = rand_field(gen, *shape), rand_field(gen, *shape)
    ref = tsnr_toy.hodge_null_loss(mask.numpy(), flat(x_hat), flat(x), weights)
    assert abs(float(HodgeNullLoss(op, hodge, weights)(x_hat, x)) - ref) < TOL


def test_hodge_null_loss_is_null_space_mse_when_compatible(shape, gen, setup):
    _, op, hodge = setup
    x_hat, x = rand_field(gen, *shape), rand_field(gen, *shape)
    loss = HodgeNullLoss(op, hodge)
    assert abs(float(loss(x_hat, x)) - float(op.null_proj(x_hat - x).pow(2).mean())) < TOL
    assert set(loss.components(x_hat, x)) == {"g", "c", "h"}
    # no ve el error en el rango de A^T
    seen = x + (x_hat - x) - op.null_proj(x_hat - x)
    assert float(loss(seen, x)) < TOL
    with pytest.raises(ValueError):
        HodgeNullLoss(op, hodge, {"z": 1.0})


@pytest.mark.parametrize("tau", [0.3, 1.0, {"g": 0.5, "c": 2.0}], ids=["0.3", "1", "por_modo"])
def test_smooth_reg_matches_oracle(shape, gen, setup, tau):
    mask, op, hodge = setup
    x_hat = rand_field(gen, *shape)
    taus = tau if isinstance(tau, dict) else {"g": tau, "c": tau}
    h = {j: (lambda lam, t=t: 1.0 - np.exp(-t * lam)) for j, t in taus.items()}
    ref = tsnr_toy.smooth_reg(mask.numpy(), flat(x_hat), h)
    assert abs(float(SmoothReg(op, hodge, tau, degree=30)(x_hat)) - ref) < TOL


def test_smooth_reg_single_mode_and_custom_filter(shape, gen, setup):
    mask, op, hodge = setup
    x_hat = rand_field(gen, *shape)
    h = {"c": lambda lam: lam / 8.0}
    reg = SmoothReg(op, hodge, modes=("c",), h={"c": lambda lam: lam / 8.0})
    assert abs(float(reg(x_hat)) - tsnr_toy.smooth_reg(mask.numpy(), flat(x_hat), h, ("c",))) < TOL


def test_smooth_reg_ignores_what_it_should(shape, gen, setup):
    _, op, hodge = setup
    reg, x = SmoothReg(op, hodge, 1.0), rand_field(gen, *shape)
    measured = x - op.null_proj(x)                      # ran(A^T): T vale 0 ahí
    assert abs(float(reg(measured))) < TOL
    assert abs(float(reg(hodge.project("h", x)))) < TOL  # sin regularizador armónico
    assert float(reg(x)) > 1e-3
    assert abs(float(reg(3 * x)) - 9 * float(reg(x))) < 1e-9
    for c in reg.coeffs.values():                        # el polinomio vale 0 en l = 0
        assert abs(float((c * torch.tensor([(-1.0) ** k for k in range(len(c))])).sum())) < 1e-14


def test_smooth_reg_penalizes_rough_null_modes_more(gen):
    shape = (16, 16)
    mask = random_mask(*shape, fraction=0.25, seed=5)
    op, hodge = KSpaceMask(mask).double(), TorusHodge(*shape)
    # tau pequeño: con tau = 1 el filtro ya está saturado en casi todo el espectro
    reg, x = SmoothReg(op, hodge, 0.1, modes=("c",)), rand_field(gen, *shape, B=8)
    smooth = SmoothNullModes(mask, 0.2, ("c",)).double().project(x)
    rough = hodge.project("c", op.null_proj(x)) - SmoothNullModes(mask, 0.8, ("c",)).double().project(x)
    per_energy = lambda v: float(reg(v)) / float(v.pow(2).mean())
    assert per_energy(smooth) < 0.7 * per_energy(rough)


def test_smooth_reg_rejects_bad_filters(shape, setup):
    _, op, hodge = setup
    with pytest.raises(ValueError):
        SmoothReg(op, hodge, modes=("c", "h"))           # la armónica no lleva regularizador
    with pytest.raises(ValueError):
        SmoothReg(op, hodge, h={"c": lambda lam: 1.0 + lam})   # h(0) != 0


def test_coefficient_loss_is_gsnr_mse(shape, gen, setup):
    mask, _, _ = setup
    S = SmoothNullModes(mask, 0.4, ("g", "c")).double()
    x_hat, x = rand_field(gen, *shape), rand_field(gen, *shape)
    loss = float(CoefficientLoss(S)(x_hat, x))
    assert abs(loss - float(S.project(x_hat - x).pow(2).mean())) < TOL
    assert abs(loss - float(S.mse(x_hat, x)) * S.rank / x[0].numel()) < TOL


def test_total_loss(shape, gen, setup):
    _, op, hodge = setup
    x_hat, x = rand_field(gen, *shape), rand_field(gen, *shape)
    data, reg = HodgeNullLoss(op, hodge), SmoothReg(op, hodge, 1.0)
    assert float(TotalLoss(data)(x_hat, x)) == float(data(x_hat, x))
    total = float(TotalLoss(data, reg, 0.1)(x_hat, x))
    assert abs(total - float(data(x_hat, x)) - 0.1 * float(reg(x_hat))) < 1e-12
    with pytest.raises(ValueError):
        TotalLoss(data, None, 0.1)
    with pytest.raises(ValueError):
        TotalLoss(data, reg, -1.0)

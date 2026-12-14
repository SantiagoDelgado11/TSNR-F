import itertools

import numpy as np
import pytest
import torch

from conftest import TOL, rand_field, rand_scalar
from oracle import tsnr_toy
from tsnr.complex.grid import d1T
from tsnr.hodge.projectors import MODES, TorusHodge
from tsnr.layer import TSNRLayer
from tsnr.metrics import norm
from tsnr.operators.kspace import KSpaceMask, random_mask

SUBSETS = [m for r in (1, 2, 3) for m in itertools.combinations(MODES, r)]


def setup(shape, seed=3):
    mask = random_mask(*shape, fraction=0.25, seed=seed)
    return mask, KSpaceMask(mask).double(), TorusHodge(*shape)


def heads(gen, shape, B=3):
    return {j: rand_field(gen, *shape, B=B) for j in MODES}


@pytest.mark.parametrize("modes", SUBSETS, ids="".join)
def test_matches_oracle(shape, gen, modes):
    mask, op, hodge = setup(shape)
    x, g = rand_field(gen, *shape), heads(gen, shape)
    out = TSNRLayer(op, hodge, modes)(op(x), g)
    ref = tsnr_toy.tsnr_layer(mask.numpy(), x.reshape(3, -1).numpy(),
                              {j: v.reshape(3, -1).numpy() for j, v in g.items()}, modes)
    assert np.abs(out.reshape(3, -1).numpy() - ref).max() < TOL


def test_matches_oracle_32(gen):
    """A 32 x 32 (el tamaño de los datos) el oráculo sigue siendo denso y exacto."""
    shape = (32, 32)
    mask, op, hodge = setup(shape, seed=0)
    x, g = rand_field(gen, *shape, B=2), heads(gen, shape, B=2)
    out = TSNRLayer(op, hodge)(op(x), g)
    ref = tsnr_toy.tsnr_layer(mask.numpy(), x.reshape(2, -1).numpy(),
                              {j: v.reshape(2, -1).numpy() for j, v in g.items()})
    assert np.abs(out.reshape(2, -1).numpy() - ref).max() < TOL


def test_data_consistency_with_random_heads(shape, gen):
    """A x_hat = y sea cual sea la salida de las cabezas."""
    _, op, hodge = setup(shape)
    x = rand_field(gen, *shape)
    y = op(x)
    x_hat = TSNRLayer(op, hodge)(y, {j: 10 * v for j, v in heads(gen, shape).items()})
    assert (norm(torch.view_as_real(op(x_hat) - y)) / norm(torch.view_as_real(y))).max() < 1e-5
    assert (x_hat - op.pinv(y)).abs().max() > 1          # las cabezas sí cambian x_hat


def test_no_gradient_part_with_g_head_off(shape, gen):
    """Datos solenoidales y cabeza g apagada: la reconstrucción no tiene parte gradiente."""
    _, op, hodge = setup(shape)
    x = d1T(rand_scalar(gen, *shape))
    x_hat = TSNRLayer(op, hodge, ("c", "h"))(op(x), heads(gen, shape))
    assert (norm(hodge.project("g", x_hat)) / norm(x_hat)).max() < 1e-5
    with_g = TSNRLayer(op, hodge, MODES)(op(x), heads(gen, shape))
    assert (norm(hodge.project("g", with_g)) / norm(with_g)).min() > 1e-2


def test_harmonic_head_is_invisible_when_dc_is_measured(shape, gen):
    """La máscara mide el DC, así que P_N Pi_h = 0: la cabeza h no aporta nada."""
    _, op, hodge = setup(shape)
    y, g = op(rand_field(gen, *shape)), heads(gen, shape)
    assert (TSNRLayer(op, hodge, ("c", "h"))(y, g) - TSNRLayer(op, hodge, ("c",))(y, g)).abs().max() < TOL


def test_rejects_bad_modes(shape):
    _, op, hodge = setup(shape)
    for modes in ((), ("x",), ("g", "g")):
        with pytest.raises(ValueError):
            TSNRLayer(op, hodge, modes)

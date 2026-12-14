import numpy as np
import pytest
import torch

from conftest import TOL
from oracle import tsnr_toy
from tsnr import diagnostics
from tsnr.hodge.projectors import MODES, TorusHodge
from tsnr.operators.kspace import KSpaceMask, random_mask


@pytest.fixture
def setup(shape):
    mask = random_mask(*shape, fraction=0.25, seed=4)
    return mask, KSpaceMask(mask).double(), TorusHodge(*shape)


def test_dense_matrices_match_oracle(shape, setup):
    mask, op, hodge = setup
    PN, P = diagnostics.projector_matrices(op, hodge)
    assert np.abs(PN.numpy() - tsnr_toy.null_projector(mask.numpy())).max() < TOL
    ref = tsnr_toy.hodge_projectors(*shape)
    for j in MODES:
        assert np.abs(P[j].numpy() - ref[j]).max() < TOL


def test_coupling_matches_oracle(shape, setup):
    mask, op, hodge = setup
    d, ref = diagnostics.diagnose(op, hodge), tsnr_toy.coupling(mask.numpy())
    assert d["dim_null"] == ref["dim_null"] and d["dim_mix"] == ref["dim_mix"]
    for j in MODES:
        for k in ("mu_op", "mu_tr", "kappa_op", "kappa_tr"):
            assert abs(d["modes"][j][k] - ref["modes"][j][k]) < 1e-7, (j, k)
        assert d["modes"][j]["dim_null_mode"] == ref["modes"][j]["dim_null_mode"]


def test_compatible_operator_does_not_mix(shape, setup):
    """Con la misma máscara en ambas componentes, P_N conmuta con los Pi_j."""
    mask, op, hodge = setup
    d = diagnostics.diagnose(op, hodge)
    n_null = int((mask == 0).sum())
    assert d["n_edges"] == 2 * shape[0] * shape[1] and d["dim_null"] == 2 * n_null
    assert d["dim_mix"] == 0 and d["mix_fraction"] == 0
    for j in ("g", "c"):
        m = d["modes"][j]
        assert m["mu_op"] < 1e-9 and m["mu_tr"] < 1e-18
        assert abs(m["kappa_op"] - 1) < 1e-9
        assert m["dim_null_mode"] == n_null
        assert abs(m["kappa_tr"] - n_null / m["dim_mode"]) < 1e-9
    h = d["modes"]["h"]                                   # el DC se mide: nada armónico es invisible
    assert h["dim_mode"] == 2 and h["dim_null_mode"] == 0 and h["kappa_op"] < 1e-9


def test_mixing_is_detected_by_trace_but_saturates_in_operator_norm():
    """Proyector nulo que no conmuta con Hodge: observar solo las aristas horizontales."""
    H = W = 8
    hodge = TorusHodge(H, W)
    keep = torch.zeros(1, 2, H, W, dtype=torch.float64)
    keep[:, 0] = 1                                        # se mide ux; uy es el espacio nulo
    PN = diagnostics.dense_matrix(lambda u: (1 - keep) * u, H, W)
    P = {j: diagnostics.dense_matrix(lambda u, j=j: hodge.project(j, u), H, W) for j in MODES}
    d = diagnostics.coupling(PN, P)
    assert d["dim_null"] == H * W and d["dim_mix"] > 0 and 0 < d["mix_fraction"] <= 1
    for j in ("g", "c"):
        assert abs(d["modes"][j]["mu_op"] - 0.5) < 1e-6   # saturado
        assert 1e-3 < d["modes"][j]["mu_tr"] < 0.5
        assert 0 < d["modes"][j]["kappa_tr"] < 1
    assert "mu_op" in diagnostics.format_report(d)


def test_named_operators_are_the_forward_models_of_gsnr():
    """El diagnóstico dice cuáles conmutan con Hodge: el desenfoque sí, el resto mezcla."""
    n, hodge, mix = 16, TorusHodge(16, 16), {}
    for name in ("blur", "sr", "mosaic", "cs", "kspace", "points"):
        op, what = diagnostics.named_operator(name, n)
        assert isinstance(what, str) and what
        d = diagnostics.diagnose(op.double(), hodge)
        assert 0 < d["dim_null"] < d["n_edges"]
        mix[name] = d["mix_fraction"]
    assert mix["blur"] == 0 and mix["kspace"] == 0               # máscaras de Fourier: compatibles
    assert mix["mosaic"] > 0.5                                   # medir una componente por sitio lo mezcla casi todo
    assert 0 < mix["sr"] < mix["mosaic"] and mix["cs"] > 0 and mix["points"] > 0
    blur, what = diagnostics.named_operator("blur", 16, sigma=2.0, rcond=0.1)
    assert (blur.sigma, blur.rcond) == (2.0, 0.1) and "sigma=2" in what
    with pytest.raises(ValueError):
        diagnostics.named_operator("inpainting", 8)

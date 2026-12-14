"""Fase 5: máscaras distintas por componente y proyección sobre ker A ∩ solenoidal."""
import numpy as np
import pytest
import torch

from conftest import dense_apply, rand_field
from oracle import tsnr_toy
from tsnr.complex.grid import d0T, d1T
from tsnr.hodge.projectors import TorusHodge
from tsnr.operators.kspace import KSpaceMask, random_mask
from tsnr.spectral.intersection import (HodgeNullIntersection, conjugate_gradient, mode_visibility,
                                        recoverable_fraction)

N = 16
TOL = 1e-9


def masks(seed=0, n=N):
    return torch.stack([random_mask(n, n, 0.25, seed=seed), random_mask(n, n, 0.25, seed=100 + seed)])


def setup(mask):
    return KSpaceMask(mask), TorusHodge(mask.shape[-2], mask.shape[-1])


def norm(u):
    return u.pow(2).sum(dim=(1, 2, 3)).sqrt()


def test_per_component_mask_matches_oracle(gen):
    mask = masks()
    op, _ = setup(mask)
    assert not op.compatible and KSpaceMask(mask[0]).compatible and KSpaceMask(torch.stack([mask[0], mask[0]])).compatible
    x = rand_field(gen, N, N)
    A = tsnr_toy.kspace_matrix(mask.numpy())
    y = torch.from_numpy(x.reshape(3, -1).numpy() @ A.T).reshape(3, 2, N, N)
    assert (op(x) - y).abs().max() < TOL
    assert (op.pinv(op(x)) - dense_apply(tsnr_toy.kspace_gram(mask.numpy()), x)).abs().max() < TOL
    assert (op.null_proj(x) - dense_apply(tsnr_toy.null_projector(mask.numpy()), x)).abs().max() < TOL
    assert (op(op.null_proj(x))).abs().max() < TOL
    # adjunto: <A x, y> = <x, A^T y>
    z = op(rand_field(gen, N, N))
    assert abs((op(x).conj() * z).sum().real - (x * op.adjoint(z)).sum()) < TOL


def test_mask_shape_is_checked():
    m = random_mask(N, N, 0.25)
    for bad in (torch.stack([m, m, m]), m[None, None], m[0]):
        with pytest.raises(ValueError):
            KSpaceMask(bad)
    no_dc = torch.stack([m, m])
    no_dc[1, 0, 0] = 0
    with pytest.raises(ValueError):
        KSpaceMask(no_dc)


@pytest.mark.parametrize("modes", [("c", "h"), ("c",), ("g",)])
def test_projection_matches_oracle(gen, modes):
    mask = masks()
    op, hodge = setup(mask)
    inter = HodgeNullIntersection(op, hodge, modes)
    v = rand_field(gen, N, N)
    p = inter.project(v)
    assert (p - dense_apply(tsnr_toy.intersection_projector(mask.numpy(), modes), v)).abs().max() < TOL
    assert inter.residual < 1e-11 and 0 < inter.iterations < inter.iters
    assert op(p).abs().max() < TOL                           # está en ker A
    assert (inter.sub(p) - p).abs().max() < TOL              # y en C
    assert (inter.project(p) - p).abs().max() < TOL          # idempotente
    if "g" not in modes:
        assert d0T(p).abs().max() < TOL                      # sin divergencia


def test_compatible_mask_reduces_to_the_product(gen):
    op, hodge = setup(masks()[0])
    inter = HodgeNullIntersection(op, hodge)
    v = rand_field(gen, N, N)
    assert (inter.project(v) - inter.product(v)).abs().max() < TOL


def test_product_is_not_the_projection_when_masks_differ(gen):
    op, hodge = setup(masks())
    inter = HodgeNullIntersection(op, hodge)
    v = rand_field(gen, N, N)
    prod, proj = inter.product(v), inter.project(v)
    assert d0T(prod).abs().max() > 1e-2                      # el producto se sale del subespacio solenoidal
    assert (norm(proj) < norm(prod) - 1e-3).all()            # y deja más sin determinar de lo que hay


def test_alternating_projections_converge_to_the_same_projector(gen):
    op, hodge = setup(masks())
    inter = HodgeNullIntersection(op, hodge)
    v = rand_field(gen, N, N)
    exact = inter.project(v)
    few, many = inter.alternating(v, 20), inter.alternating(v, 800)
    assert (many - exact).abs().max() < 1e-8
    assert (few - exact).abs().max() > 1e-4                  # lento: por eso se usa gradiente conjugado


def test_consistent_reconstruction_of_a_solenoidal_field(gen):
    mask = masks()
    op, hodge = setup(mask)
    inter = HodgeNullIntersection(op, hodge)
    x = d1T(torch.randn(4, N, N, generator=gen, dtype=torch.float64))
    y = op(x)
    x_hat = inter.consistent(y)
    assert (op(x_hat) - y).abs().max() < TOL                 # explica las medidas
    assert d0T(x_hat).abs().max() < TOL                      # solenoidal
    assert (x - x_hat - inter.project(x)).abs().max() < TOL  # el error es la parte en ker A ∩ C
    assert (norm(x - x_hat) < norm(op.null_proj(x))).all()   # mejor que A^+ y
    # con la misma máscara en ambas componentes no se gana nada sobre A^+ y
    op0, _ = setup(mask[0])
    assert (HodgeNullIntersection(op0, hodge).consistent(op0(x)) - op0.pinv(op0(x))).abs().max() < TOL


@pytest.mark.parametrize("seed", [0, 1])
def test_visibility_counts_the_intersection_dimension(seed):
    mask = masks(seed)
    hodge = TorusHodge(N, N)
    for mode in ("g", "c"):
        P = tsnr_toy.intersection_projector(mask.numpy(), (mode,))
        hidden = int((~mode_visibility(mask, hodge, mode)).sum()) - 1          # sin contar k = 0
        assert int(round(np.trace(P))) == hidden
        assert recoverable_fraction(mask, hodge, mode) == pytest.approx(1 - hidden / (N * N - 1))
    # caso compatible: se recuperan justo las frecuencias medidas
    same = mask[0]
    assert recoverable_fraction(same, hodge, "c") == pytest.approx((same.sum().item() - 1) / (N * N - 1))
    # más frecuencias que con una sola máscara, pero no más que la unión
    union = ((mask[0] + mask[1]) > 0).sum().item() - 1
    assert same.sum().item() - 1 < mode_visibility(mask, hodge, "c").sum().item() <= union


def test_conjugate_gradient_min_norm_and_zero_rhs():
    g = torch.Generator().manual_seed(0)
    Q = torch.linalg.qr(torch.randn(8, 8, generator=g, dtype=torch.float64)).Q
    lam = torch.tensor([0.0, 0.0, 0.1, 0.3, 0.5, 1.0, 2.0, 3.0], dtype=torch.float64)
    M = (Q * lam) @ Q.T
    b = (torch.randn(5, 8, generator=g, dtype=torch.float64) @ M).reshape(5, 1, 2, 4)   # en la imagen de M
    b[2] = 0
    w, used, res = conjugate_gradient(lambda p: (p.reshape(5, 8) @ M).reshape(p.shape), b)
    exact = (b.reshape(5, 8) @ torch.linalg.pinv(M)).reshape(b.shape)
    assert (w - exact).abs().max() < 1e-10 and res < 1e-11 and used <= 8 and w[2].abs().max() == 0

"""GSNR-Chebyshev: el filtro sin matrices P_N h(T) P_N contra la autodescomposición densa."""
import pytest
import torch

import train as tr
from conftest import TOL, rand_field
from tsnr.complex.graph import graph_laplacian
from tsnr.hodge.projectors import TorusHodge
from tsnr.hodge.scalar import ScalarHodge
from tsnr.layer import TSNRLayer
from tsnr.losses import FilteredLoss, NullLoss
from tsnr.models import heads
from tsnr.operators.blur import GaussianBlur
from tsnr.operators.hadamard import HadamardCS
from tsnr.operators.kspace import KSpaceMask, random_mask
from tsnr.operators.sampling import PointSampling, bayer_mask
from tsnr.operators.superres import Downsampling
from tsnr.spectral.chebfilter import (FILTERS, ChebNullFilter, build_filter, calibrate_cutoff, cheb_eval,
                                     filter_function)
from tsnr.spectral.chebyshev import cheb_coeffs
from tsnr.spectral.imagemodes import ChannelNullModes

N, C = 16, 3
SIZE = C * N * N
OPERATORS = {
    "sr": lambda: Downsampling(4),
    "mosaic": lambda: PointSampling(bayer_mask(N, N)),
    "cs": lambda: HadamardCS((N, N), 0.1),
}
CONFIGS = tr.CONFIGS / "celeba"


def image(gen, B=3):
    return torch.randn(B, C, N, N, generator=gen, dtype=torch.float64)


def dense(fn):
    basis = torch.eye(SIZE, dtype=torch.float64).reshape(SIZE, C, N, N)
    return fn(basis).reshape(SIZE, SIZE).T.contiguous()


def dense_filter(op, laplacian, h):
    """P_N h(T) P_N por autodescomposición densa de T = P_N L P_N (768 x 768)."""
    PN = dense(op.null_proj)
    T = PN @ dense(laplacian) @ PN
    lam, V = torch.linalg.eigh(0.5 * (T + T.T))
    return PN @ (V * h(lam.clamp_min(0))) @ V.T @ PN, lam


@pytest.mark.parametrize("name", list(OPERATORS))
@pytest.mark.parametrize("neighbors", (4, 8))
def test_matrix_free_filter_matches_the_dense_eigendecomposition(name, neighbors, gen):
    """k = 0, 16 x 16: h(P_N L_0 P_N) por Chebyshev = V h(Lambda) V^T de la matriz densa."""
    op, hodge = OPERATORS[name](), ScalarHodge(N, N, neighbors, "open")
    h = filter_function("heat", tau=0.5)
    filt = ChebNullFilter(op, hodge.laplacian, hodge.lmax, h, degree=40)
    F, lam = dense_filter(op, hodge.laplacian, h)
    assert lam.max() <= hodge.lmax + 1e-9                                  # el espectro de T cabe en [0, lmax]
    x = image(gen)
    ref = (x.reshape(3, -1) @ F.T).reshape(x.shape)
    assert (filt(x) - ref).abs().max() < 1e-9
    assert (dense(filt) - F).abs().max() < 1e-9                            # el operador entero, no solo tres vectores
    # con el propio polinomio en vez de h el acuerdo es exacto a cualquier grado
    low = ChebNullFilter(op, hodge.laplacian, hodge.lmax, h, degree=6)
    F_poly, _ = dense_filter(op, hodge.laplacian, low.response)
    assert (dense(low) - F_poly).abs().max() < TOL


def test_matches_the_dense_decomposition_for_edge_fields(gen):
    """k = 1: lo mismo con el laplaciano de Hodge L_1 en el toro."""
    op, hodge = KSpaceMask(random_mask(N, N, 0.25, seed=3)), TorusHodge(N, N)
    h = filter_function("step", cutoff=3.0, width=1.0)
    filt = build_filter(op, hodge, kind="step", cutoff=3.0, width=1.0, degree=60)
    n = 2 * N * N
    basis = torch.eye(n, dtype=torch.float64).reshape(n, 2, N, N)
    PN = op.null_proj(basis).reshape(n, n).T
    L = hodge.laplacian(basis).reshape(n, n).T
    lam, V = torch.linalg.eigh(PN @ L @ PN)
    F = PN @ (V * h(lam.clamp_min(0))) @ V.T @ PN
    u = rand_field(gen, N, N)
    assert (filt(u) - (u.reshape(3, -1) @ F.T).reshape(u.shape)).abs().max() < 1e-7


@pytest.mark.parametrize("name", list(OPERATORS))
def test_filter_output_lives_in_the_null_space(name, gen):
    op, hodge = OPERATORS[name](), ScalarHodge(N, N)
    filt = build_filter(op, hodge)
    x, g = image(gen), image(gen)
    y = op(x)
    assert op(filt(g)).abs().max() < TOL                                   # A F = 0
    assert (op(op.pinv(y) + filt(g)) - y).abs().max() < 1e-8               # A x_hat = y sea cual sea G
    assert abs(float((filt(x) * g).sum() - (x * filt(g)).sum())) < 1e-8    # F simétrico
    assert (filt(op.pinv(y))).abs().max() < TOL                            # F anula ran(A^T)


def test_ablation_ladder_starts_at_the_plain_null_space_projector(gen):
    """L = I: T = P_N y F = h(1) P_N; con h = 1, F = P_N. La misma implementación que con L_0."""
    op, hodge = Downsampling(4), ScalarHodge(N, N)
    x = image(gen)
    identity = build_filter(op, hodge, laplacian="identity", kind="heat", tau=0.7)
    assert identity.laplacian is None and identity.lmax == 1.0
    scale = float(torch.exp(torch.tensor(-0.7, dtype=torch.float64)))
    assert (identity(x) - scale * op.null_proj(x)).abs().max() < 1e-9
    assert (build_filter(op, hodge, kind="identity")(x) - op.null_proj(x)).abs().max() < TOL
    # los tres peldaños son filtros distintos sobre el mismo espacio nulo
    four = build_filter(op, hodge)
    eight = build_filter(op, ScalarHodge(N, N, 8, "open"))
    outs = [f(x) for f in (identity, four, eight)]
    assert all(op(o).abs().max() < TOL for o in outs)
    assert all((a - b).abs().max() > 1e-3 for a, b in ((outs[0], outs[1]), (outs[1], outs[2])))
    with pytest.raises(ValueError):
        build_filter(op, hodge, laplacian="l1")


def test_low_pass_filter_keeps_the_smooth_null_modes_of_gsnr(gen):
    """El filtro deja pasar la S de GSNR (modos suaves) y atenúa el resto del espacio nulo."""
    op, hodge = Downsampling(4), ScalarHodge(N, N)
    x = image(gen, 16)
    S = ChannelNullModes(op, (N, N), C, 0.3, dtype=torch.float64)
    smooth, rough = S.project(x), op.null_proj(x) - S.project(x)
    filt = build_filter(op, hodge, kind="step", cutoff=S.tau, width=0.3, degree=60)
    keep = lambda v: float(filt(v).pow(2).sum() / v.pow(2).sum())
    assert keep(smooth) > 0.5 > keep(rough)
    lam = torch.linspace(0, hodge.lmax, 50, dtype=torch.float64)
    heat = build_filter(op, hodge, kind="heat", tau=0.5, degree=30).response(lam)
    assert abs(float(heat[0]) - 1) < 1e-6 and (heat[1:] < heat[:-1] + 1e-9).all() and heat[-1] < 0.05


@pytest.mark.parametrize("name", list(OPERATORS))
def test_calibrated_cutoff_passes_the_fraction_p_of_gsnr(name):
    """cutoff = "auto": tr(F) / tr(P_N) = p, la fracción del espacio nulo que guarda la S de GSNR."""
    op, hodge = OPERATORS[name](), ScalarHodge(N, N)
    PN = dense(op.null_proj)
    cuts = []
    for p in (0.25, 0.5, 0.75):
        filt = build_filter(op, hodge, kind="step", cutoff="auto", width=0.5, degree=20, p=p, shape=(C, N, N))
        cuts.append(filt.cutoff)
        assert abs(float(torch.trace(dense(filt)) / torch.trace(PN)) - p) < 0.05      # traza exacta, no la estimada
    assert cuts[0] < cuts[1] < cuts[2]
    again = calibrate_cutoff(op, hodge.laplacian, hodge.lmax, 0.75, (C, N, N))
    assert again == cuts[2]                                                # determinista: mismo corte al reconstruirlo


def test_calibration_needs_the_signal_shape_and_a_valid_p():
    op, hodge = Downsampling(4), ScalarHodge(N, N)
    with pytest.raises(ValueError, match="forma"):
        build_filter(op, hodge, kind="step")
    with pytest.raises(ValueError):
        calibrate_cutoff(op, hodge.laplacian, hodge.lmax, 0.0, (C, N, N))
    assert build_filter(op, hodge, kind="step", cutoff=2.0).cutoff == 2.0
    assert build_filter(op, hodge).cutoff is None                          # el de calor no tiene corte
    # L = I: todo el espacio nulo tiene autovalor 1 y el corte calibrado cae en la transición
    flat = build_filter(op, hodge, laplacian="identity", kind="step", p=0.5, shape=(C, N, N))
    assert abs(flat.effective_p((C, N, N)) - 0.5) < 0.05


def test_effective_p_estimates_the_trace_ratio():
    op, hodge = Downsampling(4), ScalarHodge(N, N)
    h = filter_function("heat", tau=0.5)
    filt = ChebNullFilter(op, hodge.laplacian, hodge.lmax, h, degree=30)
    F, _ = dense_filter(op, hodge.laplacian, h)
    exact = float(torch.trace(F) / torch.trace(dense(op.null_proj)))
    assert abs(filt.effective_p((C, N, N), probes=64) - exact) < 0.03 and 0 < exact < 1
    assert abs(build_filter(op, hodge, kind="identity").effective_p((C, N, N)) - 1) < 1e-5


def test_chebyshev_series_evaluation(gen):
    h = filter_function("heat", tau=0.3)
    c = cheb_coeffs(h, 30, 0.0, 12.0)
    lam = torch.rand(20, generator=gen, dtype=torch.float64) * 12
    assert (cheb_eval(c, lam, 0.0, 12.0) - h(lam)).abs().max() < 1e-10
    for kind in FILTERS:
        assert filter_function(kind)(lam).shape == lam.shape
    for bad in (("heat", -1.0, 2.0, 0.5), ("step", 0.5, 2.0, 0.0), ("box", 0.5, 2.0, 0.5)):
        with pytest.raises(ValueError):
            filter_function(*bad)
    with pytest.raises(ValueError):
        ChebNullFilter(Downsampling(4), degree=-1)


def test_filtered_loss_is_the_error_seen_through_the_filter(gen):
    """Con x_hat = A^+ y + F G, la pérdida es mean(|F (G - x)|^2): el análogo de la de GSNR."""
    op, hodge = Downsampling(4), ScalarHodge(N, N)
    filt = build_filter(op, hodge)
    x, g = image(gen), image(gen)
    x_hat = op.pinv(op(x)) + filt(g)
    loss = FilteredLoss(op, filt)(x_hat, x)
    assert abs(float(loss - filt(g - x).pow(2).mean())) < 1e-12
    assert float(FilteredLoss(op, filt)(op.pinv(op(x)) + filt(x), x)) < 1e-20          # G = x: pérdida cero
    assert abs(float(NullLoss(op)(x_hat, x) - op.null_proj(x_hat - x).pow(2).mean())) < 1e-15
    with pytest.raises(ValueError):
        FilteredLoss(op, build_filter(op, hodge, learnable=True))


def test_learnable_coefficients_receive_gradients(gen):
    op, hodge = Downsampling(4), ScalarHodge(N, N)
    fixed = build_filter(op, hodge)
    filt = build_filter(op, hodge, learnable=True)
    assert [n for n, _ in filt.named_parameters()] == ["coeffs"] and list(fixed.parameters()) == []
    x = image(gen).float()
    assert (filt(x) - fixed(x)).abs().max() < 1e-4                         # empieza en el filtro fijo
    loss = (filt(x) - op.null_proj(x)).pow(2).mean()
    loss.backward()
    assert filt.coeffs.grad is not None and filt.coeffs.grad.abs().max() > 0
    assert op(filt(x)).abs().max() < 1e-4                                   # sigue en ker A con cualquier coeficiente
    with torch.no_grad():
        filt.coeffs.add_(torch.randn(filt.coeffs.shape, generator=gen))
    assert op(filt(x)).abs().max() < 1e-3


def test_layer_filters_apply_per_head(gen):
    """x_hat = A^+ y + sum_j P_N h_j(T) P_N Pi_j G_j; con h = 1 es la capa de la ec. 2."""
    op, hodge = PointSampling(bayer_mask(N, N)), ScalarHodge(N, N)
    y = op(image(gen))
    out = {j: image(gen) for j in hodge.modes}
    plain = TSNRLayer(op, hodge)(y, out)
    same = TSNRLayer(op, hodge, filters={"c": build_filter(op, hodge, kind="identity")})(y, out)
    assert (plain - same).abs().max() < 1e-9
    filt = build_filter(op, hodge)
    filtered = TSNRLayer(op, hodge, filters={"c": filt})(y, out)
    ref = op.pinv(y) + filt(hodge.project("c", out["c"])) + op.null_proj(hodge.project("h", out["h"]))
    assert (filtered - ref).abs().max() < 1e-9 and (op(filtered) - y).abs().max() < 1e-8
    with pytest.raises(ValueError):
        TSNRLayer(op, hodge, modes=("c",), filters={"h": filt})


def test_gsnr_chebyshev_net(gen):
    """Mismos parámetros que los demás métodos; con h = 1 es la red de espacio nulo y la S de GSNR con p = 1."""
    op, hodge = Downsampling(4).double(), ScalarHodge(N, N)
    kw = {"base_channel": 4, "channels": C}

    def build(method, **extra):
        torch.manual_seed(0)
        return heads.build_model(method, op, hodge, **kw, **extra).double()

    y = op(image(gen))
    nets = {m: build(m) for m in ("B1", "T2", "GC")}
    assert len({sum(p.numel() for p in n.parameters()) for n in nets.values()}) == 1
    assert isinstance(nets["GC"], heads.GSNRChebNet) and "GC" in heads.TRAINED
    assert (op(nets["GC"](y)) - y).abs().max() < 1e-8
    identity = build("GC", filt=build_filter(op, hodge, kind="identity"))
    assert (identity(y) - nets["B1"](y)).abs().max() < 1e-9
    full = build("G", S=ChannelNullModes(op, (N, N), C, 1.0, dtype=torch.float64))
    assert (identity(y) - full(y)).abs().max() < 1e-8


def test_config_builds_the_filter_and_names_the_run():
    cfg = tr.load_config(CONFIGS / "sr4_128.yaml", ["method=GC", "data.size=16", "gsnr.p=0.8"])
    op, hodge, S = tr.build_operator(cfg, "cpu")
    net = tr.build_net(cfg, op, hodge, S)
    assert S is None and isinstance(net, heads.GSNRChebNet) and net.filter.degree == 20 and net.filter.lmax == 12.0
    assert isinstance(tr.build_loss(cfg, op, hodge).data, FilteredLoss)
    named = lambda *extra: tr.run_name(tr.load_config(CONFIGS / "sr4_128.yaml", ["method=GC", "gsnr.p=0.8", *extra]))
    assert named() == "GC_celeba_n128_tr10000_w64_zeros_sr4_noise0.001_chebstepp0.8w0.5d20_8nn_seed0"
    ladder = [named("cheb.laplacian=identity"), named("graph.neighbors=4"), named()]    # L = I, 4 vecinos, 8 vecinos
    assert ladder[0].endswith("_chebstepp0.8w0.5d20LI_seed0") and ladder[1].endswith("_chebstepp0.8w0.5d20_seed0")
    assert len(set(ladder)) == 3
    assert named("cheb.laplacian=identity", "graph.neighbors=4") == ladder[0]          # con L = I el grafo no cuenta
    assert "_chebstep3.0w0.5d30_" in named("cheb.cutoff=3.0", "cheb.degree=30")
    assert "_chebstepp0.3w0.5d20_" in named("gsnr.p=0.3") and "_chebheat0.5d20_" in named("cheb.filter=heat")
    assert abs(net.filter.effective_p((C, N, N)) - cfg["gsnr"]["p"]) < 0.05           # el corte, calibrado al p de GSNR
    four = tr.load_config(CONFIGS / "sr4_128.yaml", ["method=GC", "data.size=16", "graph.neighbors=4"])
    op4, hodge4, _ = tr.build_operator(four, "cpu")
    assert tr.build_net(four, op4, hodge4).filter.lmax == 8.0
    one = tr.load_config(CONFIGS / "sr4_128.yaml", ["method=GC", "data.size=16", "cheb.laplacian=identity"])
    assert tr.build_net(one, *tr.build_operator(one, "cpu")[:2]).filter.laplacian is None
    # con los campos (k=1) el filtro va sobre L_1; el nombre de las demás corridas no cambia
    field = tr.load_config(tr.CONFIGS / "GC.yaml")
    assert tr.run_name(field) == "GC_sol_n32_trall_w64_zeros_sr4_chebstepp0.6w0.5d20_seed0"
    assert tr.run_name(tr.load_config(None, ["cheb.tau=2.0"])) == tr.run_name(tr.load_config())
    for bad in ("cheb.filter=box", "cheb.laplacian=l1", "cheb.degree=0", "cheb.degree=2.5", "cheb.cutoff=bajo"):
        with pytest.raises(ValueError):
            tr.load_config(None, [bad])


def test_128_needs_no_matrix():
    """A 128 x 128 (n = 49 152) la S densa (p < 1) no se puede construir; el filtro sí, y cumple A x_hat = y."""
    cfg = tr.load_config(CONFIGS / "sr4_128.yaml", ["method=G", "gsnr.p=0.8"])
    with pytest.raises(ValueError, match="GSNR-Chebyshev"):
        tr.build_operator(cfg, "cpu")
    cfg = tr.load_config(CONFIGS / "sr4_128.yaml", ["method=GC", "model.base_channel=4"])
    op, hodge, S = tr.build_operator(cfg, "cpu")
    net = tr.build_net(cfg, op, hodge, S)
    x = torch.rand(2, 3, 128, 128, generator=torch.Generator().manual_seed(0))
    y = op(x)
    with torch.no_grad():
        x_hat = net(y)
    assert x_hat.shape == x.shape and (op(x_hat) - y).abs().max() < 1e-4

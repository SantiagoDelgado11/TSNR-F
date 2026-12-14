"""§6 (esqueleto): score por componente de Hodge y muestreo estilo DDNM con A x_hat = y."""
import pytest
import torch

from tsnr.generative.ddnm import NoiseSchedule, ddnm_sample, diffusion_loss, hodge_noise, q_sample
from tsnr.generative.score import ComponentScore
from tsnr.hodge.projectors import TorusHodge
from tsnr.hodge.scalar import ScalarHodge
from tsnr.operators.hadamard import HadamardCS
from tsnr.operators.kspace import KSpaceMask, random_mask
from tsnr.operators.sampling import PointSampling, bayer_mask
from tsnr.operators.superres import Downsampling

N = 16
OPERATORS = {
    "sr": lambda: Downsampling(4),
    "mosaic": lambda: PointSampling(bayer_mask(N, N)),
    "cs": lambda: HadamardCS((N, N), 0.1),
}


def score_net(hodge, channels, seed=0, **kw):
    torch.manual_seed(seed)
    return ComponentScore(hodge, channels, base_channel=4, **kw).double().eval()


def test_score_is_the_sum_of_projected_heads(gen):
    hodge = ScalarHodge(N, N)
    net = score_net(hodge, 3)
    x = torch.randn(2, 3, N, N, generator=gen, dtype=torch.float64)
    with torch.no_grad():
        heads, comps, eps = net.heads(x, 0.3), net.components(x, 0.3), net(x, 0.3)
    assert net.modes == ("c", "h") and all(v.shape == x.shape for v in heads.values())
    assert (eps - comps["c"] - comps["h"]).abs().max() < 1e-12
    for j in hodge.modes:                                               # cada cabeza solo aporta su componente
        assert (hodge.project(j, eps) - comps[j]).abs().max() < 1e-12
        assert (comps[j] - hodge.project(j, heads[j])).abs().max() < 1e-12
    with torch.no_grad():                                               # depende del tiempo; t por muestra
        assert (net(x, 0.9) - eps).abs().max() > 1e-6
        assert (net(x, torch.tensor([0.3, 0.9], dtype=torch.float64))[0] - eps[0]).abs().max() < 1e-12
    only_c = score_net(hodge, 3, modes=("c",))
    with torch.no_grad():
        assert hodge.project("h", only_c(x, 0.5)).abs().max() < 1e-12   # sin cabeza armónica no hay media
    with pytest.raises(ValueError):
        ComponentScore(hodge, 3, modes=("g",))


def test_score_for_edge_fields_has_three_heads(gen):
    hodge = TorusHodge(N, N)
    net = score_net(hodge, 2)
    u = torch.randn(2, 2, N, N, generator=gen, dtype=torch.float64)
    with torch.no_grad():
        comps = net.components(u, 0.5)
    assert set(comps) == {"g", "c", "h"} and net.unet.conv_last.out_channels == 6
    assert (hodge.project("g", comps["c"])).abs().max() < 1e-9


def test_schedule():
    s = NoiseSchedule(100)
    assert s.alpha_bar.shape == (100,) and (s.alpha_bar[1:] < s.alpha_bar[:-1]).all() and 0 < s.alpha_bar[-1] < 1
    assert s.subsequence(None) == list(range(99, -1, -1)) and s.subsequence(5) == [99, 74, 50, 25, 0]
    assert s.subsequence(1) == [99] and float(s.time(99)) == 1.0 and float(s.time(0)) == 0.0
    for bad in (0, 101):
        with pytest.raises(ValueError):
            s.subsequence(bad)
    with pytest.raises(ValueError):
        NoiseSchedule(10, 0.5, 0.1)


def test_hodge_noise_has_one_level_per_component(gen):
    hodge = TorusHodge(N, N)
    shape = (64, 2, N, N)
    white = hodge_noise(hodge, shape, generator=gen, dtype=torch.float64)
    assert abs(float(white.pow(2).mean()) - 1) < 0.05
    eps = hodge_noise(hodge, shape, {"g": 0.0, "c": 2.0}, generator=gen, dtype=torch.float64)
    parts = hodge.split(eps)
    assert parts["g"].abs().max() < 1e-9                                 # sin ruido en la parte gradiente
    ratio = float(parts["c"].pow(2).mean() / hodge.project("c", white).pow(2).mean())
    assert abs(ratio - 4) < 0.5                                          # el doble de amplitud en la rotacional
    with pytest.raises(ValueError):
        hodge_noise(hodge, shape, {"x": 1.0})


def test_forward_process_and_loss(gen):
    hodge, s = ScalarHodge(N, N), NoiseSchedule(50)
    x0 = torch.rand(4, 3, N, N, generator=gen, dtype=torch.float64)
    eps = torch.randn(x0.shape, generator=gen, dtype=torch.float64)
    assert (q_sample(x0, 0, eps, s) - x0).abs().max() < 0.05            # casi sin ruido en t = 0
    late = q_sample(x0, torch.tensor([49, 49, 49, 49]), eps, s)
    assert (late - s.alpha_bar[49].sqrt() * x0 - (1 - s.alpha_bar[49]).sqrt() * eps).abs().max() < 1e-12
    net = score_net(hodge, 3).train()
    loss = diffusion_loss(net, x0, s, generator=torch.Generator().manual_seed(1))
    loss.backward()
    assert torch.isfinite(loss) and loss > 0
    assert all(p.grad is not None for p in net.parameters())
    # con w_j = 1 es el error cuadrático medio; el peso de una componente lo cambia
    heavy = diffusion_loss(net, x0, s, weights={"h": 10.0}, generator=torch.Generator().manual_seed(1))
    assert heavy > loss


@pytest.mark.parametrize("name", list(OPERATORS))
@pytest.mark.parametrize("eta", (0.0, 0.85))
def test_ddnm_sampling_keeps_the_measurements_with_any_network(name, eta, gen):
    """A x_hat = y en la salida y en cada paso, con una red sin entrenar."""
    op, hodge = OPERATORS[name](), ScalarHodge(N, N)
    net = score_net(hodge, 3)
    x = torch.rand(2, 3, N, N, generator=gen, dtype=torch.float64)
    y = op(x)
    steps = []
    x_hat = ddnm_sample(net, op, y, NoiseSchedule(40), steps=8, eta=eta, generator=gen,
                        callback=lambda t, x0: steps.append((t, float((op(x0) - y).abs().max()))))
    assert x_hat.shape == x.shape and torch.isfinite(x_hat).all()
    assert (op(x_hat) - y).abs().max() < 1e-8
    assert [t for t, _ in steps] == NoiseSchedule(40).subsequence(8) and max(r for _, r in steps) < 1e-8
    assert (op.pinv(op(x_hat)) - op.pinv(y)).abs().max() < 1e-8          # la parte de rango es la de las medidas
    assert op.null_proj(x_hat).abs().max() > 1e-3                        # y el espacio nulo lo pone el prior


def test_ddnm_for_edge_fields_and_determinism(gen):
    op, hodge = KSpaceMask(random_mask(N, N, 0.25, seed=0)).double(), TorusHodge(N, N)
    net = score_net(hodge, 2)
    y = op(torch.randn(2, 2, N, N, generator=gen, dtype=torch.float64))
    sample = lambda seed, **kw: ddnm_sample(net, op, y, NoiseSchedule(30), steps=6,
                                            generator=torch.Generator().manual_seed(seed), **kw)
    a, b, c = sample(0), sample(0), sample(1)
    assert torch.equal(a, b) and not torch.equal(a, c)                   # reproducible por semilla
    assert (op(a) - y).abs().max() < 1e-8
    quiet = sample(0, levels={"g": 0.0})                                 # otro ruido por componente, misma garantía
    assert (op(quiet) - y).abs().max() < 1e-8 and not torch.equal(quiet, a)
    with pytest.raises(ValueError):
        sample(0, eta=1.5)

import pytest
import torch

from tsnr.complex.grid import d0T, d1
from tsnr.data import cifar
from tsnr.hodge.projectors import TorusHodge

pytestmark = pytest.mark.usefixtures("cifar_data")

F64 = torch.float64
IDX = torch.arange(64)


def energy(u):
    return u.pow(2).sum(dim=(1, 2, 3))


def split_fractions(u):
    parts = TorusHodge(cifar.SIZE, cifar.SIZE).split(u)
    return {j: energy(v) / energy(u) for j, v in parts.items()}


def test_splits_are_disjoint_and_fixed():
    train, val = cifar.split_indices("train"), cifar.split_indices("val")
    assert len(train) == 45000 and len(val) == cifar.N_VAL == 5000
    assert len(set(train.tolist()) | set(val.tolist())) == 50000
    assert torch.equal(val, cifar.split_indices("val"))          # semilla fija
    assert torch.equal(cifar.split_indices("test"), torch.arange(10000))


def test_load_shapes():
    x, y = cifar.load_cifar10("test")
    assert x.shape == (10000, 3, 32, 32) and x.dtype == torch.uint8
    assert y.shape == (10000,) and set(y.tolist()) == set(range(10))
    assert cifar.load_cifar10("train")[0].shape == (45000, 3, 32, 32)
    assert cifar.load_cifar10("val")[0].shape == (5000, 3, 32, 32)


def test_native_resolution():
    for kind in cifar.KINDS:
        u = cifar.CIFARFields("val", kind).batch(IDX)
        assert u.shape == (64, 2, 32, 32) and u.dtype == torch.float32


@pytest.mark.parametrize("kind", cifar.KINDS)
def test_zero_mean(kind):
    """Sin parte armónica: la media espacial de cada componente es cero."""
    u = cifar.CIFARFields("val", kind, dtype=F64).batch(IDX)
    assert u.mean(dim=(2, 3)).abs().max() < 1e-14
    assert split_fractions(u)["h"].max() < 1e-26


def test_solenoidal_has_no_gradient_or_harmonic_part():
    u = cifar.CIFARFields("val", "sol", dtype=F64).batch(IDX)
    parts = TorusHodge(32, 32).split(u)
    assert parts["g"].abs().max() < 1e-14 and parts["h"].abs().max() < 1e-14
    assert d0T(u).abs().max() < 1e-13                             # divergencia nula
    assert (energy(u) / u[0].numel() - 1).abs().max() < 1e-12     # RMS 1


@pytest.mark.parametrize("kind", ["coupled", "indep"])
def test_mixed_energy_split(kind):
    ds = cifar.CIFARFields("val", kind, grad_fraction=0.3, dtype=F64)
    psi, phi = ds.potentials(IDX)
    ok = (psi.flatten(1).abs().amax(1) > 0) & (phi.flatten(1).abs().amax(1) > 0)
    frac = split_fractions(ds.batch(IDX)[ok])
    assert (frac["g"] - 0.3).abs().max() < 1e-12 and (frac["c"] - 0.7).abs().max() < 1e-12
    assert (energy(ds.batch(IDX)[ok]) / (2 * 32 * 32) - 1).abs().max() < 1e-12


def test_parts_come_from_their_potentials():
    """La parte rotacional es rot(psi) y la gradiente grad(phi), salvo escala."""
    ds = cifar.CIFARFields("val", "coupled", dtype=F64)
    psi, phi = ds.potentials(IDX)
    parts = TorusHodge(32, 32).split(ds.batch(IDX))
    sol = cifar.CIFARFields("val", "sol", dtype=F64).batch(IDX)
    assert (parts["c"] - 0.5 ** 0.5 * sol).abs().max() < 1e-12
    assert d1(parts["g"]).abs().max() < 1e-12                     # irrotacional
    assert (parts["g"] - 0.5 ** 0.5 * cifar.potentials_to_field(torch.zeros_like(psi), phi, 0.5) * 2 ** 0.5
            ).abs().max() < 1e-12


def test_coupled_and_independent_share_psi_but_not_phi():
    a = cifar.CIFARFields("val", "coupled", dtype=F64)
    b = cifar.CIFARFields("val", "indep", dtype=F64)
    assert torch.equal(a.potentials(IDX)[0], b.potentials(IDX)[0])
    assert not torch.equal(a.potentials(IDX)[1], b.potentials(IDX)[1])
    # la pareja es otra imagen de la misma partición, fija entre corridas
    assert (b.partner != torch.arange(len(b))).all()
    assert torch.equal(b.partner.sort().values, torch.arange(len(b)))
    assert torch.equal(b.partner, cifar.CIFARFields("val", "indep").partner)
    assert torch.equal(b.potentials(IDX)[1], a.potentials(b.partner[IDX])[1])


def test_window_goes_to_potentials():
    """El potencial se anula hacia el borde; no hay costura al envolver en el toro."""
    w = cifar.edge_window(32, 3)
    assert w.max() == 1 and w[0] < 0.1 and (w[3:-3] == 1).all() and torch.allclose(w, w.flip(0))
    assert (cifar.edge_window(32, 0) == 1).all()
    ds = cifar.CIFARFields("val", "sol", dtype=F64)
    psi, _ = ds.potentials(IDX)
    border = torch.cat([psi[:, 0], psi[:, -1], psi[:, :, 0], psi[:, :, -1]], 1).abs()
    assert border.mean() < 0.1 * psi[:, 3:-3, 3:-3].abs().mean()
    # la vorticidad en las filas y columnas del borde no supera la del interior
    vort = d1(ds.batch(IDX)).abs()
    edge = torch.cat([vort[:, 0], vort[:, -1], vort[:, :, 0], vort[:, :, -1]], 1)
    assert edge.max() <= vort.flatten(1).max() and edge.mean() < vort[:, 4:-4, 4:-4].mean()


def test_constant_channel_gives_zero_potential():
    flat = torch.full((2, 32, 32), 0.3, dtype=F64)
    assert cifar.to_potential(flat).abs().max() == 0
    psi = cifar.to_potential(torch.rand(2, 32, 32, dtype=F64, generator=torch.Generator().manual_seed(0)))
    u = cifar.potentials_to_field(psi, torch.zeros_like(psi))
    assert torch.isfinite(u).all()


def test_tensor_and_getitem_match_batch():
    ds = cifar.CIFARFields("val", "indep")
    idx = torch.tensor([0, 7, 3, 4999])
    full = ds.tensor()
    assert full.shape == (5000, 2, 32, 32)
    assert torch.allclose(full[idx], ds.batch(idx), atol=1e-6)
    assert torch.allclose(ds[7], ds.batch([7])[0])


def test_rejects_bad_arguments():
    with pytest.raises(ValueError):
        cifar.CIFARFields("val", "vortices")
    with pytest.raises(ValueError):
        cifar.CIFARFields("dev", "sol")
    with pytest.raises(ValueError):
        cifar.CIFARFields("val", "coupled", grad_fraction=1.0)
    with pytest.raises(ValueError):
        cifar.edge_window(4, 3)

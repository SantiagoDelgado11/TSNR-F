import pytest
import torch

from tsnr.models.unet import UNetLeon


def small(padding_mode="circular"):
    torch.manual_seed(0)
    return UNetLeon(2, 4, padding_mode).double().eval()


def test_output_shape():
    x = torch.randn(3, 2, 16, 24, dtype=torch.float64)
    assert small()(x).shape == x.shape


def test_rejects_sizes_not_multiple_of_8():
    with pytest.raises(ValueError):
        small()(torch.randn(1, 2, 20, 16, dtype=torch.float64))


def test_circular_padding_is_equivariant_on_the_torus():
    """Trasladar la entrada 8 celdas (el paso total de la red) traslada la salida."""
    net, x = small("circular"), torch.randn(2, 2, 32, 32, dtype=torch.float64)
    with torch.no_grad():
        for shift, dim in ((8, -1), (16, -2), (-8, -2)):
            assert (net(x.roll(shift, dim)) - net(x).roll(shift, dim)).abs().max() < 1e-9


def test_zero_padding_sees_the_border():
    net, x = small("zeros"), torch.randn(2, 2, 32, 32, dtype=torch.float64)
    with torch.no_grad():
        assert (net(x.roll(8, -1)) - net(x).roll(8, -1)).abs().max() > 1e-6


def test_defaults_are_the_network_of_gsnr():
    """UNetLeon(n_channels, base_channel=64) con relleno de ceros, como en `other_models.py`."""
    from torch import nn
    net = UNetLeon()
    convs = [m for m in net.modules() if isinstance(m, nn.Conv2d)]
    assert len(convs) == 15 and net.conv_last.kernel_size == (1, 1) and net.conv_last.out_channels == 2
    assert all(c.padding_mode == "zeros" and c.padding == (1, 1) for c in convs if c.kernel_size == (3, 3))
    assert net.dconv_down1[0].in_channels == 2 and net.dconv_down1[0].out_channels == 64
    assert net.dconv_down4[0].out_channels == 512                    # 4 niveles: 64, 128, 256, 512
    assert isinstance(net.maxpool, nn.MaxPool2d) and net.upsample.mode == "nearest"
    assert not any(isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)) for m in net.modules())
    ref = UNetLeon(2, 64, "zeros")
    assert [(k, v.shape) for k, v in net.state_dict().items()] == [(k, v.shape) for k, v in ref.state_dict().items()]


def test_same_parameters_as_gsnr():
    """Nombres y tamaños de GSNR: sus pesos se cargan sin cambios."""
    a, b = UNetLeon(2, 8, "circular").state_dict(), UNetLeon(2, 8, "zeros").state_dict()
    assert list(a) == list(b) and all(a[k].shape == b[k].shape for k in a)
    assert a["dconv_down1.0.weight"].shape == (8, 2, 3, 3)
    assert a["dconv_up3.0.weight"].shape == (32, 96, 3, 3)
    assert a["conv_last.weight"].shape == (2, 8, 1, 1)
    n = sum(p.numel() for p in UNetLeon(2, 64).parameters())
    assert n == 7_782_402


def test_periodic_conv_matches_torch_circular_padding():
    """PeriodicConv2d = nn.Conv2d(padding_mode="circular"): mismos pesos, misma salida."""
    from torch import nn
    from tsnr.models.unet import PeriodicConv2d
    torch.manual_seed(0)
    ours, ref = PeriodicConv2d(3, 5).double(), nn.Conv2d(3, 5, 3, padding=1, padding_mode="circular").double()
    assert [(k, v.shape) for k, v in ours.state_dict().items()] == [(k, v.shape) for k, v in ref.state_dict().items()]
    ref.load_state_dict(ours.state_dict())
    x = torch.randn(2, 3, 8, 12, dtype=torch.float64, requires_grad=True)
    assert (ours(x) - ref(x)).abs().max() < 1e-12
    g1, = torch.autograd.grad(ours(x).pow(2).sum(), x)
    g2, = torch.autograd.grad(ref(x).pow(2).sum(), x)
    assert (g1 - g2).abs().max() < 1e-10

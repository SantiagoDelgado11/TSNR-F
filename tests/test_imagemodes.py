"""S de GSNR para imágenes: modos nulos más suaves del grafo, canal a canal."""
import pytest
import torch

from conftest import TOL
from tsnr.complex.graph import graph_laplacian
from tsnr.operators.hadamard import HadamardCS
from tsnr.operators.sampling import PointSampling, bayer_mask, mosaic_mask
from tsnr.operators.superres import Downsampling
from tsnr.spectral import imagemodes
from tsnr.spectral.graphmodes import GraphNullModes
from tsnr.spectral.imagemodes import ChannelNullModes, channel_null_spectrum

N, C = 8, 3
OPERATORS = {
    "sr": lambda: Downsampling(4),
    "mosaic": lambda: PointSampling(bayer_mask(N, N)),
    "cs": lambda: HadamardCS((N, N), 0.25),
}


def image(gen, B=4, channels=C):
    return torch.randn(B, channels, N, N, generator=gen, dtype=torch.float64)


@pytest.mark.parametrize("name", list(OPERATORS))
@pytest.mark.parametrize("neighbors", (4, 8))
def test_modes_are_eigenvectors_of_T_inside_the_null_space(name, neighbors, gen):
    op = OPERATORS[name]()
    spectrum = channel_null_spectrum(op, (N, N), C, neighbors, "open")
    assert len(spectrum) == C
    for c, (lam, V) in enumerate(spectrum):
        q = len(lam)
        assert V.shape == (q, N * N) and (lam[1:] >= lam[:-1] - 1e-12).all() and lam.min() >= 0
        assert (V @ V.T - torch.eye(q, dtype=torch.float64)).abs().max() < TOL
        v = torch.zeros(q, C, N, N, dtype=torch.float64)
        v[:, c] = V.reshape(q, N, N)
        assert op(v).abs().max() < TOL                                        # dentro de ker A
        Tv = op.null_proj(graph_laplacian(op.null_proj(v), neighbors, "open"))
        assert (Tv - lam[:, None, None, None] * v).abs().max() < 1e-8          # T v = lam v
    # dim ker A: lo que P_N deja libre
    size = C * N * N
    PN = op.null_proj(torch.eye(size, dtype=torch.float64).reshape(size, C, N, N)).reshape(size, size)
    assert sum(len(lam) for lam, _ in spectrum) == round(float(torch.trace(PN)))


@pytest.mark.parametrize("name", list(OPERATORS))
def test_S_is_an_orthonormal_basis_of_a_subspace_of_ker_A(name, gen):
    op = OPERATORS[name]()
    S = ChannelNullModes(op, (N, N), C, 0.5, dtype=torch.float64)
    x = image(gen)
    c = S(x)
    assert c.shape == (4, S.rank) and 0 < S.rank < S.n_null and S.rank == sum(S.ranks)
    assert abs(S.p_eff - 0.5) < 0.2 and S.p_eff >= 0.5 - 1e-9
    assert (S(S.adjoint(c)) - c).abs().max() < TOL                             # S S^T = I
    P = S.project(x)
    assert (S.project(P) - P).abs().max() < TOL and op(P).abs().max() < TOL
    y = image(gen)
    assert abs(float((S.project(x) * y).sum() - (x * S.project(y)).sum())) < 1e-8      # simétrico
    assert (S.energy(c) - P.reshape(4, -1).pow(2).sum(1)).abs().max() < 1e-8
    # con todos los modos, S^T S es el proyector al espacio nulo
    full = ChannelNullModes(op, (N, N), C, 1.0, dtype=torch.float64)
    assert full.rank == full.n_null and (full.project(x) - op.null_proj(x)).abs().max() < 1e-8


def test_matches_the_joint_decomposition_when_channels_do_not_mix(gen):
    """Con un operador que no mezcla canales, la S por canal es la de la matriz entera."""
    op = PointSampling(mosaic_mask(N, N))                    # 2 canales, máscara distinta en cada uno
    x = image(gen, channels=2)
    for p in (0.3, 0.6, 1.0):
        joint = GraphNullModes(op, (N, N), p, "periodic", dtype=torch.float64)
        by_channel = ChannelNullModes(op, (N, N), 2, p, 4, "periodic", dtype=torch.float64)
        assert by_channel.rank == joint.rank and abs(by_channel.tau - joint.tau) < 1e-9
        assert (by_channel.project(x) - joint.project(x)).abs().max() < 1e-8


def test_identical_channels_share_one_decomposition():
    spectrum = channel_null_spectrum(Downsampling(4), (N, N), C)
    assert spectrum[0][1] is spectrum[1][1] is spectrum[2][1]
    bayer = channel_null_spectrum(PointSampling(bayer_mask(N, N)), (N, N), C)
    assert len(bayer[1][0]) == N * N // 2 and len(bayer[0][0]) == len(bayer[2][0]) == 3 * N * N // 4


def test_smoother_modes_have_less_graph_energy(gen):
    op = Downsampling(4)
    x = image(gen, 16)
    energy = lambda u: float((u * graph_laplacian(u, 4, "open")).sum())
    low = ChannelNullModes(op, (N, N), C, 0.3, dtype=torch.float64).project(x)
    rest = op.null_proj(x) - low
    assert energy(low) / float(low.pow(2).sum()) < energy(rest) / float(rest.pow(2).sum())


def test_rejects_bad_arguments(monkeypatch):
    op = Downsampling(4)
    for p in (0.0, 1.5):
        with pytest.raises(ValueError):
            ChannelNullModes(op, (N, N), C, p)
    with pytest.raises(ValueError):                                            # espectro de otro nº de canales
        ChannelNullModes(op, (N, N), C, 0.5, spectrum=channel_null_spectrum(op, (N, N), 2))

    class Mixing(Downsampling):                                                # P_N que mezcla canales
        def null_proj(self, x):
            return super().null_proj(x.roll(1, 1))

    with pytest.raises(ValueError, match="mezcla canales"):
        channel_null_spectrum(Mixing(4), (N, N), C)
    monkeypatch.setattr(imagemodes, "MAX_DENSE", 32)                           # demasiado grande para la densa
    with pytest.raises(ValueError, match="GSNR-Chebyshev"):
        channel_null_spectrum(op, (N, N), C)
    with pytest.raises(ValueError, match=f"gsnr.max_pixels={N * N}"):          # el error dice cómo subir el límite
        ChannelNullModes(op, (N, N), C, 0.5)
    raised = ChannelNullModes(op, (N, N), C, 0.5, max_dense=N * N)             # ... y subiéndolo, se calcula
    assert raised.rank > 0 and op(raised.project(torch.randn(2, C, N, N))).abs().max() < 1e-5

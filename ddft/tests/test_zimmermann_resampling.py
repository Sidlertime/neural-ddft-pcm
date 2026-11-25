"""The Zimmermann force must use the paper's window (half-width 2.8 sigma at 0.01 sigma), independent of our grid
(bug before 2026-11-24: the 561-bin window was cut on our dz32 grid = 17.5 sigma)."""
import numpy as np
import torch
from neural_ddft.models.zimmermann_net import ZimmermannNet
from neural_ddft.physics.force_factory import zimmermann_profile_force, _fourier_resample


def _profile(n=320, L=10.0):
    z = np.arange(n) * L / n
    rho = 0.6 + 0.1 * np.sin(2 * np.pi * z / L) + 0.05 * np.cos(6 * np.pi * z / L)
    v = 0.2 * np.sin(4 * np.pi * z / L)
    return torch.tensor(rho[None], dtype=torch.float32), torch.tensor(v[None], dtype=torch.float32), L / n


def test_fourier_resample_roundtrip():
    rho, _, _ = _profile()
    back = _fourier_resample(_fourier_resample(rho, 1000), 320)
    assert torch.allclose(back, rho, atol=1e-5)


def test_window_is_grid_independent():
    torch.manual_seed(0)
    net = ZimmermannNet().eval()
    rho, v, dx = _profile(320)
    rho2, v2, dx2 = _profile(640)
    f1 = zimmermann_profile_force(net, rho, v, dx)
    f2 = zimmermann_profile_force(net, rho2, v2, dx2)[:, ::2]   # same physical points
    assert torch.allclose(f1, f2, atol=1e-4)


def test_matches_paper_grid_directly():
    """On a profile already at 0.01 sigma (1000 bins / 10 sigma), the result equals the plain 561-bin windowing."""
    torch.manual_seed(0)
    net = ZimmermannNet().eval()
    rho, v, dx = _profile(1000)
    f = zimmermann_profile_force(net, rho, v, dx)
    x = torch.stack([rho, 0 * rho, 0 * rho, v], 1)
    w = torch.nn.functional.pad(x, (280, 280), mode="circular").unfold(2, 561, 1)[0].permute(1, 0, 2)
    with torch.no_grad():
        ref = net(w)[:, 2][None]
    assert torch.allclose(f, ref, atol=1e-5)

"""Static check of internal-force functionals against the measured MD force (force sampling), no solver.

Compares, on MD frames of one corrected dataset, the per-particle internal force f_int(z,t) = F_int/n with
  - PCM only:            f_eq[rho] (with kT)
  - PCM + our f_sup net:  f_eq[rho] + f_sup^net[rho, v]   (label-trained SuperadiabaticNet, rho/v only)
  - Zimmermann et al. 2024 (pretrained, kT = 1.5, overdamped) with our v, and with v = 0 (its adiabatic part).

Zimmermann input: rho and (v_x, v_y, v_z) in a window of half-width 2.8 sigma at 0.01 sigma resolution (561 points),
trained on 10 sigma boxes with 1000 bins. Our profiles (320 bins over 10 sigma) are resampled periodically (Fourier)
to 1000 bins, the windows are taken there exactly as in the paper, and the output is sampled back at our bins.
Caveats: their model is trained at kT = 1.5 (ours 2) and their velocity unit is sigma/tau_B (tau_B = sigma^2 gamma/eps),
so this is a zero-shot test of a foreign functional; the adiabatic (v = 0) part is the cleanest comparison.

Run from neural-ddft-pcm/ddft:
  python scripts/labels/zimmermann_static_check.py --md ../data/lj_data/ref_3a_full_langevin_01/avg_2000 \
      --net results/corrected_eta0912/train/T2/3a_full_labels_inverted_min/checkpoints/final.ckpt --out <dir>
"""
import argparse, json, os, sys
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import superadiabatic_from_md as S
from neural_ddft.models.factory import _load_base_model
from neural_ddft.models.model import SuperadiabaticNet
from neural_ddft.models.zimmermann_net import ZimmermannNet

N_Z, HALF = 1000, 280          # Zimmermann grid: 1000 bins over 10 sigma, window 2*280+1 = 561 bins (half-width 2.8 sigma)


def fourier_resample(x, n_new):
    """Periodic band-limited resampling along the last axis (exact for smooth periodic profiles)."""
    n = x.shape[-1]
    X = np.fft.rfft(x, axis=-1)
    Y = np.zeros(x.shape[:-1] + (n_new // 2 + 1,), dtype=complex)
    m = min(X.shape[-1], Y.shape[-1])
    Y[..., :m] = X[..., :m]
    return np.fft.irfft(Y, n=n_new, axis=-1) * (n_new / n)


def zimmermann_force(net, rho, v, device):
    """rho, v: (T, 320) on our grid -> f_int^Z (T, 320). Windows exactly as in the paper on the 0.01-sigma grid."""
    r1, v1 = fourier_resample(rho, N_Z), fourier_resample(v, N_Z)
    out = np.zeros_like(r1)
    with torch.no_grad():
        for t in range(r1.shape[0]):
            x = torch.tensor(np.stack([r1[t], 0 * v1[t], 0 * v1[t], v1[t]]), dtype=torch.float32, device=device)
            w = F.pad(x[None], (HALF, HALF), mode="circular")[0].unfold(1, 2 * HALF + 1, 1)   # (4, 1000, 561)
            out[t] = net(w.permute(1, 0, 2)).cpu().numpy()[:, 2]
    # back to our 320 bins (bin centres coincide with the box: both grids start at 0, periodic)
    return fourier_resample(out, rho.shape[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", required=True)
    ap.add_argument("--net", required=True, help="label-trained SuperadiabaticNet checkpoint (rho/v only)")
    ap.add_argument("--zimmermann", default="models/zimmermann_pytorch.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", default="0:400:4")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    raw, V, r = S.load(a.md)
    dx = r[1] - r[0]
    sm = {k: gaussian_filter1d(v, 3.0, axis=1, mode="wrap") for k, v in raw.items()}
    n = np.maximum(sm["n"], 1e-3); v = sm["vz"] / n
    f_meas = sm["fz_int"] / n
    sl = slice(*[int(x) for x in a.frames.split(":")])
    n, v, f_meas = n[sl], v[sl], f_meas[sl]
    times = (np.arange(400)[sl] + 1) * S.DT_FRAME

    base = _load_base_model("models/c2_dz32.ckpt", dx, "cpu").eval()
    f_eq = S.f_eq_of(n, base, dx)
    ck = torch.load(a.net, map_location="cpu", weights_only=False)
    net = SuperadiabaticNet(channels=16, **{k: x for k, x in ck.items() if k.startswith("use_")})
    net.load_state_dict(ck["state_dict"]); net.eval()
    with torch.no_grad():
        tt = lambda x: torch.tensor(x, dtype=torch.float32)
        f_sup = net(tt(n), tt(v), tt(S.dz(n, dx)), tt(S.dz(v, dx))).numpy()

    zn = ZimmermannNet().to(device)
    zn.load_state_dict(torch.load(a.zimmermann, map_location=device)); zn.eval()
    f_z = zimmermann_force(zn, n, v, device)
    f_z0 = zimmermann_force(zn, n, 0 * v, device)

    preds = {"PCM f_eq": f_eq, "PCM + f_sup net": f_eq + f_sup, "Zimmermann (our v)": f_z, "Zimmermann (v = 0)": f_z0}
    windows = {"0-0.5": (0, 0.5), "0.5-1.5": (0.5, 1.5), "1.5-4": (1.5, 4.01), "all": (0, 4.01)}
    e = slice(4, -4)
    res = {}
    for name, f in preds.items():
        res[name] = {}
        for wn, (lo, hi) in windows.items():
            m = (times > lo) & (times <= hi)
            w = n[m][:, e]
            res[name][wn] = float(np.sqrt(np.sum(w * (f[m][:, e] - f_meas[m][:, e]) ** 2) / np.sum(w)))
    ref = {wn: float(np.sqrt(np.sum(n[(times > lo) & (times <= hi)][:, e] * f_meas[(times > lo) & (times <= hi)][:, e] ** 2)
                             / np.sum(n[(times > lo) & (times <= hi)][:, e]))) for wn, (lo, hi) in windows.items()}
    json.dump({"rho_weighted_rmse_vs_measured_f_int": res, "rms_measured_f_int": ref, "md": a.md, "net": a.net},
              open(f"{a.out}/zimmermann_static_check.json", "w"), indent=1)
    print("rho-weighted RMSE vs measured f_int (rms of f_int itself:", {k: round(x, 3) for k, x in ref.items()}, ")")
    for name, d in res.items():
        print(f"  {name:22s}", "  ".join(f"{wn}: {x:.3f}" for wn, x in d.items()))

    z = np.linspace(0, 10, n.shape[1], endpoint=False)
    for k in (np.argmin(abs(times - 0.3)), np.argmin(abs(times - 3.0))):
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.plot(z, f_meas[k], "k--", lw=2, label="MD (measured)")
        for (name, f), c in zip(preds.items(), ["#eb6834", "#2a78d6", "#1a9e77", "#8a8a8a"]):
            ax.plot(z, f[k], color=c, lw=1.8, label=name)
        ax.set_xlabel(r"$z$ [$\sigma$]"); ax.set_ylabel(r"$f_\mathrm{int}$ [$\epsilon/\sigma$]")
        ax.set_title(f"{os.path.basename(os.path.dirname(a.md.rstrip('/')))}, t = {times[k]:.2f} tau"); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(f"{a.out}/f_int_t{times[k]:.2f}.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()

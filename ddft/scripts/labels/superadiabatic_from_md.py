"""The superadiabatic force measured in MD (force sampling), the inverted labels, and trained nets on MD frames.

Everything is a force per particle on the cell centres (pipeline smoothing in z, sigma = 3 bins).

1.  f_sup^MD     = F_int/n - f_eq[rho_MD]                 (true superadiabatic internal force)
    f_sup^solver = f_sup^MD - (eta/rho) d2v - (1/n) dz(n (T_z - kT))
                   = what the solver's f_sup has to supply (viscosity is a separate term in the solver,
                     and the solver's ideal pressure assumes a uniform kT)
2.  f_sup^inv    = m (dt v + v dz v + gamma v) + (kT/rho) dz rho + dz V - (eta/rho) d2v - f_eq[rho]
                   (inversion of the solver momentum equation from rho, v only; equals f_sup^solver
                    up to noise, by the exact MD momentum balance)
3.  trained SuperadiabaticNet(s) evaluated on MD frames vs f_sup^solver

Run from neural-ddft-pcm/ddft:
  python scripts/labels/superadiabatic_from_md.py --md ../data/lj_data/ref_3a_full_langevin_01/avg_2000 \
      --out results/analysis/superadiabatic_3a --nets models/final/T1/3a_full_min.ckpt
"""
import argparse, glob, json, os
import h5py
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

from neural_ddft.models.factory import _load_base_model
from neural_ddft.models.model import SuperadiabaticNet, CONFIG_FLAGS

KT, M, GAMMA, DT_FRAME, DT_SOLVER = 2.0, 1.0, 0.1, 0.01, 1e-4


def load(md):
    fs = sorted(glob.glob(f"{md}/collection.*.h5"))
    d = {k: [] for k in ("n", "vz", "fz_int", "kzz")}
    for f in fs:
        with h5py.File(f, "r") as fp:
            for k in d:
                d[k].append(np.array(fp[k]).ravel())
            V = np.array(fp["V"]).ravel()
            r = np.array(fp["r"]).ravel()
    return {k: np.array(v) for k, v in d.items()}, V, r


def dz(x, dx):
    return (np.roll(x, -1, -1) - np.roll(x, 1, -1)) / (2 * dx)


def d2z(x, dx):
    return (np.roll(x, -1, -1) - 2 * x + np.roll(x, 1, -1)) / dx ** 2


def dt(x):
    return np.gradient(x, DT_FRAME, axis=0)


PCM_SCALE = KT   # the PCM network outputs beta F_exc, so f_eq = -kT dz d(beta F)/drho (set to 1 for the old, wrong solver)


def f_eq_of(rho, base, dx):
    r = torch.tensor(rho, dtype=torch.float32, requires_grad=True)
    F = base(r.unsqueeze(1))
    g = torch.autograd.grad(F.sum(), r)[0].numpy() / dx       # d(beta F)/drho
    return -PCM_SCALE * dz(g, dx)


def wrms(x, w):
    return float(np.sqrt(np.sum(w * x ** 2) / np.sum(w)))


def stats(name, f, ref, rho, v, mask):
    w = rho[mask]
    fs, vv = f[mask], v[mask]
    rows = mask.any(1)
    power = np.sum(np.where(mask, rho * f * v, 0.0), axis=1)[rows]
    return {
        "rms": wrms(fs, w),
        "rms_over_f_eq": wrms(fs, w) / wrms(ref[mask], w),
        "corr_with_v": float(np.sum(w * fs * vv) / np.sqrt(np.sum(w * fs ** 2) * np.sum(w * vv ** 2))),
        "power_negative_fraction": float(np.mean(power < 0)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eta", type=float, default=0.9121, help="shear viscosity (Green-Kubo at T = 2)")
    ap.add_argument("--sigma_z", type=float, default=3.0)
    ap.add_argument("--sigma_v", type=float, default=8.0, help="z smoothing (bins) of v for the second derivative in the viscous term")
    ap.add_argument("--edge", type=int, default=4, help="bins excluded at each box edge (the MD box is not periodic in z)")
    ap.add_argument("--sigma_t", type=float, default=2.0, help="time smoothing (frames) for the inversion only")
    ap.add_argument("--nets", nargs="*", default=[])
    ap.add_argument("--no_kT", action="store_true", help="old (wrong) solver convention: f_eq without the kT factor")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    global PCM_SCALE
    if a.no_kT:
        PCM_SCALE = 1.0

    raw, V, r = load(a.md)
    dx = r[1] - r[0]
    sm = {k: gaussian_filter1d(v, a.sigma_z, axis=1, mode="wrap") for k, v in raw.items()}
    n, J, Fint, kzz = sm["n"], sm["vz"], sm["fz_int"], sm["kzz"]
    v = J / np.maximum(n, 1e-3)
    Tz = (kzz - M * n * v ** 2) / np.maximum(n, 1e-3)        # thermal part of the kinetic stress
    T, X = n.shape
    t = (np.arange(T) + 1) * DT_FRAME

    base = _load_base_model("models/c2_dz32.ckpt", dx, "cpu").eval()
    f_eq = f_eq_of(n, base, dx)
    f_int = Fint / np.maximum(n, 1e-3)
    f_sup_md = f_int - f_eq
    v_s = gaussian_filter1d(raw["vz"], a.sigma_v, axis=1, mode="wrap") / np.maximum(gaussian_filter1d(raw["n"], a.sigma_v, axis=1, mode="wrap"), 1e-3)
    f_visc = a.eta / np.maximum(n, 1e-3) * d2z(v_s, dx)
    f_temp = dz(n * (Tz - KT), dx) / np.maximum(n, 1e-3)
    f_sup_solver = f_sup_md - f_visc - f_temp

    # inversion (P4): time-smoothed fields so that dt v is usable
    nt = gaussian_filter1d(n, a.sigma_t, axis=0, mode="nearest")
    vt = gaussian_filter1d(v, a.sigma_t, axis=0, mode="nearest")
    vt_s = gaussian_filter1d(v_s, a.sigma_t, axis=0, mode="nearest")
    f_eq_t = f_eq_of(nt, base, dx)
    f_sup_inv = (M * (dt(vt) + vt * dz(vt, dx) + GAMMA * vt) + KT * dz(nt, dx) / np.maximum(nt, 1e-3)
                 + dz(np.broadcast_to(V, nt.shape), dx) - a.eta / np.maximum(nt, 1e-3) * d2z(vt_s, dx) - f_eq_t)

    windows = {"0-0.5": t <= 0.5, "0.5-1.5": (t > 0.5) & (t <= 1.5), "1.5-4": t > 1.5, "3.5-4 (near-static)": t > 3.5, "all": t > 0}
    inner = np.zeros(X, bool); inner[a.edge:X - a.edge] = True
    out = {"T_mean_from_Tz": float(np.sum(n * Tz) / np.sum(n))}
    # static checks in the near-static window: the measured internal force must obey the force balance
    # f_int = kT dz ln n + dz V (sum rule), and the PCM force should reproduce it: slope ~1 with the kT factor
    m_s = (t > 3.5)[:, None] & inner[None, :]
    def fit(x, y):   # least-squares slope through the origin and correlation, density-weighted
        w = n[m_s]
        return {"slope": float(np.sum(w * x[m_s] * y[m_s]) / np.sum(w * x[m_s] ** 2)),
                "corr": float(np.sum(w * x[m_s] * y[m_s]) / np.sqrt(np.sum(w * x[m_s] ** 2) * np.sum(w * y[m_s] ** 2)))}
    flow = (t > 0.5) & (t <= 1.0)   # local kinetic temperature while the fluid flows (DDFT assumes a uniform kT)
    occupied = n > 0.1
    out["local_T_0.5-1"] = {"p5": float(min(np.percentile(Tz[i][occupied[i]], 5) for i in np.where(flow)[0])),
                            "p95": float(max(np.percentile(Tz[i][occupied[i]], 95) for i in np.where(flow)[0]))}
    out["static_checks_3.5-4"] = {
        "f_int vs kT dz ln n + dz V (sum rule)": fit(KT * dz(np.log(np.maximum(n, 1e-3)), dx) + dz(np.broadcast_to(V, n.shape), dx), f_int),
        "f_int vs f_eq (PCM with kT)": fit(f_eq if PCM_SCALE != 1.0 else KT * f_eq, f_int),
        "f_int vs f_eq (PCM without kT, report solver)": fit((f_eq / PCM_SCALE) if PCM_SCALE != 1.0 else f_eq, f_int),
    }
    # static check of the adiabatic sum rule at t ~ 0 and late
    for name, m in windows.items():
        mask = m[:, None] & inner[None, :]
        w = {
            "f_eq": stats("f_eq", f_eq, f_eq, n, v, mask),
            "f_sup_MD": stats("md", f_sup_md, f_eq, n, v, mask),
            "f_visc (eta d2v / rho)": stats("visc", f_visc, f_eq, n, v, mask),
            "f_temp (T_z != kT)": stats("temp", f_temp, f_eq, n, v, mask),
            "f_sup_solver (target)": stats("solver", f_sup_solver, f_eq, n, v, mask),
            "f_sup_inverted": stats("inv", f_sup_inv, f_eq, n, v, mask),
        }
        diff = f_sup_inv - f_sup_solver
        w["inversion_error_rel"] = wrms(diff[mask], n[mask]) / wrms(f_sup_solver[mask], n[mask])
        out[name] = w

    # trained nets on MD frames
    nets = {}
    for ck in a.nets:
        c = torch.load(ck, map_location="cpu")
        net = SuperadiabaticNet(channels=16, **{f: c[f] for f in CONFIG_FLAGS if f in c}).eval()
        net.load_state_dict(c["state_dict"])
        tt = lambda x: torch.tensor(np.ascontiguousarray(x), dtype=torch.float32)
        dvdt, dndt = dt(vt), dt(nt)
        kw = {}
        if net.use_vext: kw["v_ext"] = tt(np.broadcast_to(V, n.shape))
        if net.use_rho_prev: kw["rho_prev"] = tt(n - DT_SOLVER * dndt)
        if net.use_v_prev: kw["v_prev"] = tt(v - DT_SOLVER * dvdt)
        if net.use_accel: kw["accel"] = tt(dvdt)
        if net.use_gamma: kw["gamma"] = tt(np.full_like(n, GAMMA))
        if net.use_eta: kw["eta"] = tt(np.full_like(n, a.eta))
        with torch.no_grad():
            fn = net(tt(n), tt(v), tt(dz(n, dx)), tt(dz(v, dx)), **kw).numpy()
        key = os.path.relpath(ck, "models/final") if os.path.abspath(ck).startswith(os.path.abspath("models/final")) else ck
        res = {}
        for name, m in windows.items():
            mask = m[:, None] & inner[None, :]
            s = stats(key, fn, f_eq, n, v, mask)
            wgt = n[mask]
            s["corr_with_target"] = float(np.sum(wgt * fn[mask] * f_sup_solver[mask]) /
                                          np.sqrt(np.sum(wgt * fn[mask] ** 2) * np.sum(wgt * f_sup_solver[mask] ** 2)))
            s["rms_ratio_to_target"] = wrms(fn[mask], wgt) / wrms(f_sup_solver[mask], wgt)
            res[name] = s
        nets[key] = (fn, res)
        out[f"net {key}"] = res

    json.dump(out, open(f"{a.out}/summary.json", "w"), indent=1)
    print(f"T from T_z: {out['T_mean_from_Tz']:.3f}")
    print(f"local T_z (5-95 %, rho > 0.1) for 0.5 < t <= 1 tau: {out['local_T_0.5-1']['p5']:.2f} - {out['local_T_0.5-1']['p95']:.2f}")
    for k, v in out["static_checks_3.5-4"].items():
        print(f"static check (3.5-4 tau): {k:48s} slope {v['slope']:.3f}  corr {v['corr']:.3f}")
    for name in windows:
        print(f"--- window {name} --- inversion error (rel. to solver target): {out[name]['inversion_error_rel']:.2f}")
        for k, s_ in out[name].items():
            if isinstance(s_, dict):
                print(f"  {k:24s} rms {s_['rms']:.3f}  rms/f_eq {s_['rms_over_f_eq']:.2f}  corr(f,v) {s_['corr_with_v']:+.2f}  P<0 {s_['power_negative_fraction']:.2f}")
        for key in nets:
            s_ = out[f"net {key}"][name]
            print(f"  net {key:20s} rms {s_['rms']:.3f}  corr(f,v) {s_['corr_with_v']:+.2f}  corr(net,target) {s_['corr_with_target']:+.2f}  rms/target {s_['rms_ratio_to_target']:.2f}")

    # figures
    lim = np.percentile(np.abs(f_sup_solver), 99)
    panels = [("f_eq (PCM)", f_eq), ("f_sup^MD = F_int/n − f_eq", f_sup_md),
              ("solver target f_sup", f_sup_solver), ("inverted f_sup", f_sup_inv)]
    panels += [(f"old net {k}", fn) for k, (fn, _) in nets.items()]
    fig, ax = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.8), sharey=True)
    for x, (title, f) in zip(ax, panels):
        im = x.imshow(f.T, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim,
                      extent=[t[0], t[-1], r[0], r[-1]])
        x.set_title(title, fontsize=9); x.set_xlabel("t [τ]")
    ax[0].set_ylabel("z [σ]"); fig.colorbar(im, ax=ax, shrink=0.8)
    fig.savefig(f"{a.out}/force_maps.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(1, 4, figsize=(16, 3.6))
    for x, tt_ in zip(ax, [0.1, 0.5, 1.0, 2.0]):
        i = int(round(tt_ / DT_FRAME)) - 1
        x.plot(r, f_sup_md[i], label="f_sup^MD")
        x.plot(r, f_sup_solver[i], label="solver target")
        x.plot(r, f_sup_inv[i], "--", label="inverted")
        for k, (fn, _) in nets.items():
            x.plot(r, fn[i], ":", label=f"old net {os.path.basename(k)}")
        x.plot(r, 0.3 * v[i] / max(np.abs(v[i]).max(), 1e-9) * lim, color="gray", lw=0.8, label="v (scaled)")
        x.set_title(f"t = {t[i]:.2f}"); x.grid(alpha=.3)
    ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{a.out}/force_profiles.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()

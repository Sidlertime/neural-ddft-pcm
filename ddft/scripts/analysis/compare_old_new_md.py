"""Old-protocol 3a MD (report data) vs corrected 3a MD: how large is the difference?

C1  RMSE(t) old vs new of rho, J and v=J/n (pipeline smoothing), next to the PCM-only error scale
C2  temperature T_z = kzz/n (new data only)
C3  continuity check: continuity step driven by MD velocity, v=J/n vs (wrong) v=J, old and new data

Run from neural-ddft-pcm/ddft in the neural-ddft env:
  python scripts/analysis/compare_old_new_md.py --old ../data/lj_data/ref_3a_langevin_01/avg_2000 \
      --new ../data/lj_data/ref_3a_full_langevin_01/avg_2000 --pcm_old results/report/eval/baseline/3a --out <dir>
--old is MD from the report protocol (mdext v1.0-report), --pcm_old a PCM-only rollout started from its first frame.
"""
import argparse, glob, json, os, sys
import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "scripts/tools")
from neural_ddft.data.dataset import MDWindowDataset
from neural_ddft.utils.metrics import per_frame_rmse

LJ = "../data/lj_data"
OLD = f"{LJ}/ref_3a_langevin_01/avg_2000"
NEW = f"{LJ}/ref_3a_fixT_langevin_01/avg_2000"
PCM_OLD = "results/report/eval/baseline/3a"   # PCM-only rollout started from old MD frame 0
DT_FRAME = 0.01


def load(path, mode):
    ds = MDWindowDataset(path, window_size=1, md_velocity=mode)
    return ds.rho_traj.numpy(), ds.v_traj.numpy(), ds


def raw(path, key):
    fs = sorted(glob.glob(f"{path}/collection.*.h5"))
    out = []
    for f in fs:
        with h5py.File(f, "r") as fp:
            out.append(np.array(fp[key]).ravel() if key in fp else None)
    return None if out[0] is None else np.array(out)


def rmse_t(a, b):
    return np.sqrt(np.mean((a - b) ** 2, axis=1))


def continuity_err(rho, v, dx, L, res, n_frames):
    from continuity_diagnostic import run_variant
    r = run_variant(rho[:n_frames + 1], v[:n_frames + 1], dx, L, res, dt=1e-4, n_substeps=100,
                    hold_velocity="average")
    ref = np.mean((rho[1:n_frames + 1] - rho[:n_frames]) ** 2, axis=1)
    return r["mse"], ref


def main():
    global NEW, OLD, PCM_OLD
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--new", default=NEW)
    ap.add_argument("--old", default=OLD)
    ap.add_argument("--pcm_old", default=PCM_OLD, help="PCM-only rollout from the old MD start")
    ap.add_argument("--c3_frames", type=int, default=150, help="frames for the continuity check (it is slow)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    NEW, OLD, PCM_OLD = a.new, a.old, a.pcm_old
    res = {}

    rho_o, v_o, ds = load(OLD, "velocity")
    _, J_o, _ = load(OLD, "current")
    rho_n, v_n, _ = load(NEW, "velocity")
    _, J_n, _ = load(NEW, "current")
    T = min(len(rho_o), len(rho_n))
    t = (np.arange(T) + 1) * DT_FRAME
    rho_o, v_o, J_o, rho_n, v_n, J_n = (x[:T] for x in (rho_o, v_o, J_o, rho_n, v_n, J_n))

    # ---------------- C1 ----------------
    d = {k: rmse_t(*p) for k, p in {"rho": (rho_o, rho_n), "J": (J_o, J_n), "v": (v_o, v_n)}.items()}
    tp, pcm_rho, pcm_v = per_frame_rmse(PCM_OLD, OLD, md_velocity="velocity")
    tpn, pcm_rho_new, pcm_v_new = per_frame_rmse(PCM_OLD, NEW, md_velocity="velocity")
    windows = {"0-0.5": t <= 0.5, "0.5-1.5": (t > 0.5) & (t <= 1.5), "1.5-4": t > 1.5, "all": t > 0}
    c1 = {}
    for name, m in windows.items():
        pm = np.isin(np.round(tp, 4), np.round(t[m], 4))
        pn = np.isin(np.round(tpn, 4), np.round(t[m], 4))
        c1[name] = {
            "old_vs_new_rho": float(np.sqrt(np.mean(d["rho"][m] ** 2))),
            "old_vs_new_v": float(np.sqrt(np.mean(d["v"][m] ** 2))),
            "old_vs_new_J": float(np.sqrt(np.mean(d["J"][m] ** 2))),
            "pcm_vs_oldMD_rho": float(np.sqrt(np.mean(pcm_rho[pm] ** 2))),
            "pcm_vs_oldMD_v": float(np.sqrt(np.mean(pcm_v[pm] ** 2))),
            "pcm_vs_newMD_rho": float(np.sqrt(np.mean(pcm_rho_new[pn] ** 2))),
            "pcm_vs_newMD_v": float(np.sqrt(np.mean(pcm_v_new[pn] ** 2))),
            "rms_rho_new": float(np.sqrt(np.mean(rho_n[m] ** 2))),
            "rms_v_new": float(np.sqrt(np.mean(v_n[m] ** 2))),
            "rms_v_old": float(np.sqrt(np.mean(v_o[m] ** 2))),
            "max_abs_v_new": float(np.abs(v_n[m]).max()),
            "max_abs_v_old": float(np.abs(v_o[m]).max()),
        }
    res["C1"] = c1
    res["rho_min"] = {"old_t0": float(rho_o[0].min()), "new_t0": float(rho_n[0].min()),
                      "old_end": float(rho_o[-1].min()), "new_end": float(rho_n[-1].min())}

    z = ds.r if hasattr(ds, "r") else np.arange(rho_n.shape[1]) * ds.dr
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(t, d["rho"], label="old MD vs new MD")
    ax[0].plot(tp, pcm_rho, "--", label="PCM-only vs old MD")
    ax[0].plot(tpn, pcm_rho_new, ":", label="PCM-only vs new MD")
    ax[0].set(xlabel="t [τ]", ylabel="RMSE ρ", title="density")
    ax[1].plot(t, d["v"], label="old MD vs new MD (v=J/n)")
    ax[1].plot(tp, pcm_v, "--", label="PCM-only vs old MD (v=J/n)")
    ax[1].plot(tpn, pcm_v_new, ":", label="PCM-only vs new MD (v=J/n)")
    ax[1].set(xlabel="t [τ]", ylabel="RMSE v", title="velocity")
    for x in ax:
        x.legend(); x.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(f"{a.out}/c1_rmse_old_vs_new.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(2, 4, figsize=(16, 6), sharex=True)
    for j, tt in enumerate([0.01, 0.2, 1.0, 4.0]):
        i = min(int(round(tt / DT_FRAME)) - 1, T - 1)
        ax[0, j].plot(rho_o[i], label="old"); ax[0, j].plot(rho_n[i], label="new")
        ax[1, j].plot(v_o[i]); ax[1, j].plot(v_n[i])
        ax[0, j].set_title(f"t={t[i]:.2f}")
    ax[0, 0].set_ylabel("ρ"); ax[1, 0].set_ylabel("v = J/n"); ax[0, 0].legend()
    fig.tight_layout(); fig.savefig(f"{a.out}/c1_profiles_old_vs_new.png", dpi=150); plt.close(fig)

    # ---------------- C2 ----------------
    kzz, n_raw = raw(NEW, "kzz"), raw(NEW, "n")
    if kzz is not None:
        kzz, n_raw = kzz[:T], n_raw[:T]
        Tz = kzz / np.maximum(n_raw, 1e-3)
        Tbar = kzz.sum(1) / n_raw.sum(1)            # density-weighted mean temperature
        ok = n_raw > 0.1                            # local T only where there are particles
        Tloc_lo = np.array([np.percentile(Tz[i][ok[i]], 5) for i in range(T)])
        Tloc_hi = np.array([np.percentile(Tz[i][ok[i]], 95) for i in range(T)])
        res["C2"] = {f"t={tt}": {"T_mean": float(Tbar[int(round(tt / DT_FRAME)) - 1]),
                                 "T_local_p5": float(Tloc_lo[int(round(tt / DT_FRAME)) - 1]),
                                 "T_local_p95": float(Tloc_hi[int(round(tt / DT_FRAME)) - 1])}
                     for tt in (0.01, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0)}
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        ax[0].plot(t, Tbar, label="⟨T⟩ (ρ-weighted)")
        ax[0].fill_between(t, Tloc_lo, Tloc_hi, alpha=.3, label="local T_z, 5-95 % (ρ>0.1)")
        ax[0].axhline(2, color="k", ls=":"); ax[0].set(xlabel="t [τ]", ylabel="T"); ax[0].legend()
        im = ax[1].imshow(np.where(ok, Tz, np.nan).T, aspect="auto", origin="lower", cmap="coolwarm",
                          vmin=1.5, vmax=2.5, extent=[t[0], t[-1], 0, Tz.shape[1] * ds.dr])
        ax[1].set(xlabel="t [τ]", ylabel="z [σ]", title="T_z(z,t) = kzz/n"); plt.colorbar(im, ax=ax[1])
        fig.tight_layout(); fig.savefig(f"{a.out}/c2_temperature.png", dpi=150); plt.close(fig)

    # ---------------- C3 ----------------
    c3 = {}
    nf = min(a.c3_frames, T - 1)
    fig, ax = plt.subplots(figsize=(9, 4))
    for lbl, rho, v in [("new, v=J/n", rho_n, v_n), ("new, v=J (old pipeline)", rho_n, J_n),
                        ("old, v=J/n", rho_o, v_o), ("old, v=J (old pipeline)", rho_o, J_o)]:
        mse, ref = continuity_err(rho, v, ds.dr, ds.box_length, ds.domain_resolution, nf)
        c3[lbl] = {"mean_err_over_signal": float(mse.mean() / ref.mean()),
                   "first_0.5tau": float(mse[:50].mean() / ref[:50].mean())}
        ax.semilogy(t[:nf], np.sqrt(mse / ref), label=lbl)
    ax.set(xlabel="t [τ]", ylabel="RMSE(continuity pred) / RMS(frame change)", title="C3 continuity check, 3a")
    ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(f"{a.out}/c3_continuity.png", dpi=150); plt.close(fig)
    res["C3"] = c3

    json.dump(res, open(f"{a.out}/summary.json", "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

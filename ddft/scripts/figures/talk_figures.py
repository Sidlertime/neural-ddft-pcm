"""
Static figures of the talk (corrected data, experiments/final.yaml and final_hard.yaml), from the evaluations.

Bar charts: Delta rho / Delta v vs PCM-only (time-paired trajectory RMSE), mean +/- std over seeds.
Values are cached in <out>/values.json (key = manifest:table:row index); rows with missing
evaluations are skipped and reported. Re-run after new evaluations with --refresh to recompute.

Run from neural-ddft-pcm/ddft:
    python scripts/figures/talk_figures.py --out results/figures [--only bars rmse fsup hard dt] [--refresh]
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from neural_ddft.utils import experiments as X
from neural_ddft.utils import paths
from neural_ddft.utils.metrics import per_frame_rmse

sys.path.insert(0, os.path.join(paths.DDFT_ROOT, "scripts", "reproduce"))
from tables import row_values  # noqa: E402

OUT = os.path.join(paths.RESULTS_ROOT, "figures")
CACHE = os.path.join(OUT, "values.json")
FINAL = "experiments/final.yaml"
HARD = "experiments/final_hard.yaml"

# reference palette (dataviz skill), light mode
C_RHO, C_V, C_PCM, C_3, C_4 = "#2a78d6", "#eb6834", "#7a7974", "#1baf7a", "#6250d6"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.size": 15, "axes.titlesize": 17, "axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 14,
    "legend.fontsize": 13, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100, "savefig.dpi": 200,
})

# (figure name, title, [(table of FINAL, row index, short label), ...])
BARS = [
    ("supervision_3a", "3a: how the correction is trained (η 0.912, 2000 trials)", [
        ("supervision", 0, "end-to-end (report method), 3 seeds"),
        ("supervision", 1, "sampled force labels, 3 seeds"),
        ("supervision", 2, "inverted labels (from ρ, v), 3 seeds"),
        ("supervision", 3, "end-to-end + inverted labels, 2 seeds"),
    ]),
    ("channels_3a", "3a: end-to-end input channels (η 0.912, 2000 trials)", [
        ("channels", 0, "ρ, v only, 3 seeds"),
        ("channels", 1, "+ acceleration"),
        ("channels", 2, "+ history + V_ext"),
        ("channels", 3, "+ gradients + history + accel. + V_ext"),
        ("channels", 4, "all channels (report)"),
    ]),
    ("e2e_potentials", "End-to-end, ρ/v only (η 0.912, 2000 trials)", [
        ("e2e_self", 0, "3a: self, 3 seeds"),
        ("e2e_self", 1, "s1: self, 2 seeds"),
        ("e2e_self", 2, "mg2: self, 2 seeds"),
        ("e2e_self", 3, "s2: self, 2 seeds"),
        ("e2e_joint", 0, "3a: joint 4, 2 seeds"),
        ("e2e_joint", 1, "s1: joint 4, 2 seeds"),
        ("e2e_joint", 2, "mg2: joint 4, 2 seeds"),
        ("e2e_joint", 3, "s2: joint 4, 2 seeds"),
        ("e2e_joint", 4, "gausin1 (unseen, 500 trials): joint 4, 2 seeds"),
        ("e2e_zero_shot", 0, "s1: zero-shot from 3a"),
        ("e2e_zero_shot", 1, "mg2: zero-shot from 3a"),
        ("e2e_zero_shot", 3, "gausin1 (500 trials): zero-shot from 3a"),
    ]),
    ("e2e_self", "End-to-end, ρ/v only, trained and tested on the same potential", [
        ("e2e_self", 0, "3a, 3 seeds"),
        ("e2e_self", 1, "s1, 2 seeds"),
        ("e2e_self", 2, "mg2, 2 seeds"),
        ("e2e_self", 3, "s2, 2 seeds"),
    ]),
    ("generalisation_labels", "Inverted labels, ρ/v only: self vs joint 4 (η 0.912)", [
        ("labels_generalisation_full", i, lab) for i, lab in enumerate([
            "3a: self", "3a: joint 4", "s1: self", "s1: joint 4", "mg2: self", "mg2: joint 4",
            "s2: self", "s2: joint 4", "gausin1: self", "gausin1: zero-shot joint 4", "gausin1: zero-shot 3a"])
    ]),
    ("output_forms_3a", "3a: output forms, all trained on force labels", [
        ("supervision", 2, "PCM + vector f_sup, 3 seeds"),
        ("output_forms", 0, "PCM + PFT  (f_sup = −∂P/∂v / ρ)"),
        ("output_forms", 3, "PCM + vector f_sup, joint 4"),
        ("output_forms", 2, "full f_int net (no PCM), joint 4"),
    ]),
    ("unseen_gausin1", "gausin1, unseen (500 trials)", [
        ("output_forms", 7, "PCM + f_sup, joint 4"),
        ("output_forms", 6, "full f_int net (no PCM), joint 4"),
        ("labels_generalisation", 12, "PCM + f_sup, trained on gausin1 (500 trials)"),
    ]),
]


def load_cache():
    try:
        with open(CACHE) as f:
            return json.load(f)
    except OSError:
        return {}


def values(cache, manifest_path, table, i, refresh):
    key = f"{manifest_path}:{table}:{i}"
    if key in cache and not refresh:
        return cache[key]
    m = X.load(os.path.join(paths.DDFT_ROOT, manifest_path))
    row = X.table_rows(m, table)[i]
    v = row_values(m, row)
    if v is None:
        return None
    cache[key] = {"label": row.label, "models": row.models, "target": row.target,
                  "d_rho": [float(x) for x in v[0]], "d_v": [float(x) for x in v[1]], "note": v[2]}
    return cache[key]


def bar_figure(name, title, rows, cache, refresh):
    data, missing = [], []
    for table, i, lab in rows:
        v = values(cache, FINAL, table, i, refresh)
        (data.append((lab, v)) if v else missing.append(lab))
    if missing:
        print(f"  {name}: missing {missing}")
    if not data:
        return
    n = len(data)
    fig, ax = plt.subplots(figsize=(11, 1.0 + 0.62 * n))
    y = np.arange(n)[::-1]
    h = 0.36
    for k, (key, col, lab) in enumerate([("d_rho", C_RHO, "density Δρ"), ("d_v", C_V, "velocity Δv")]):
        mean = np.array([100 * np.mean(v[key]) for _, v in data])
        std = np.array([100 * np.std(v[key], ddof=1) if len(v[key]) > 1 else 0 for _, v in data])
        yy = y + (h / 2 + 0.02) * (1 if k == 0 else -1)
        ax.barh(yy, mean, height=h, color=col, label=lab, zorder=2)
        ax.errorbar(mean, yy, xerr=np.where(std > 0, std, np.nan), fmt="none", ecolor=INK, elinewidth=1.2,
                    capsize=3, zorder=3)
        for xm, xs, yv in zip(mean, std, yy):
            txt = f"{xm:+.0f}%".replace("-", "−") + (f" ± {xs:.1f}" if 0 < xs < 1 else f" ± {xs:.0f}" if xs > 0 else "")
            off = -(xs + 2.5) if xm < 0 else (xs + 2.5)
            ax.text(xm + off, yv, txt, va="center", ha="right" if xm < 0 else "left", fontsize=12, color=INK2)
    ax.set_yticks(y, [lab for lab, _ in data])
    ax.axvline(0, color=INK, lw=1.2, zorder=4)
    lo = min(-70, 100 * min(min(np.mean(v["d_rho"]), np.mean(v["d_v"])) for _, v in data) - 25)
    hi = max(10, 100 * max(max(np.mean(v["d_rho"]), np.mean(v["d_v"])) for _, v in data) + 20)
    ax.set_xlim(lo, hi)
    ax.set_xlabel("change of trajectory RMSE vs PCM-only  (negative = better)")
    ax.xaxis.grid(True, color=GRID, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title(title, loc="left", pad=12)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower right", frameon=False, ncol=2)
    fig.tight_layout(rect=[0, 0.07 + 0.1 / n, 1, 1])
    path = os.path.join(OUT, f"bars_{name}.png")
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print(f"  wrote {path} ({n} rows)")


def rmse_figure():
    """RMSE vs time on 3a_full: PCM-only, end-to-end (seed 42), inverted labels (seed 42)."""
    m = X.load(os.path.join(paths.DDFT_ROOT, FINAL))
    d = m["defaults"]
    md = paths.md_dir("3a_full")
    runs = [("PCM only", None, C_PCM, "-"), ("end-to-end (report method)", "T1/3a_full_min", C_RHO, "-"),
            ("inverted force labels", "T2/3a_full_labels_inverted_min", C_V, "--")]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    for lab, model, col, ls in runs:
        e = X.Evaluation(model, "3a_full", d["gamma"], d["dt"], d["t_range"])
        if not X.is_done(e, m):
            print(f"  rmse: missing {lab}")
            continue
        t, r, v = per_frame_rmse(e.out_dir(d), md, md_velocity=d["md_velocity"])
        axes[0].plot(t, r, color=col, ls=ls, lw=2.2, label=lab)
        axes[1].plot(t, v, color=col, ls=ls, lw=2.2, label=lab)
    for ax, q in zip(axes, ["density  RMSE(ρ)", "velocity  RMSE(v)"]):
        ax.set_xlabel("t / τ")
        ax.set_title(q, loc="left")
        ax.set_xlim(0, 4)
        ax.set_ylim(bottom=0)
        ax.yaxis.grid(True, color=GRID)
    axes[0].legend(frameon=False)
    fig.suptitle("3a (2000 trials, η 0.912): error vs MD over time", x=0.01, ha="left", fontsize=17)
    fig.tight_layout()
    path = os.path.join(OUT, "rmse_vs_time_3a.png")
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print(f"  wrote {path}")


def fsup_figure():
    """Measured f_sup (inverted label, unsmoothed source) vs learned f_sup (end-to-end, labels), 3a_full."""
    from glob import glob
    m = X.load(os.path.join(paths.DDFT_ROOT, FINAL))
    d = m["defaults"]
    lab = np.load(os.path.join(paths.DDFT_ROOT, X.label_file(m, "3a_full_inverted")))
    wall = lab["rho"] < 0.05   # (near-)empty wall region: f_sup per particle undefined there
    panels = [("inverted label (from MD ρ, v)", np.where(wall, np.nan, lab["label"]))]
    for title, model in [("end-to-end net", "T1/3a_full_min"), ("label-trained net", "T2/3a_full_labels_inverted_min")]:
        out = X.Evaluation(model, "3a_full", d["gamma"], d["dt"], d["t_range"]).out_dir(d)
        files = sorted(glob(os.path.join(out, "f_sup*.npy")), key=lambda f: float(os.path.basename(f)[5:-4]))
        arr = np.array([np.load(f) for f in files])
        panels.append((title, np.where(wall[:len(arr)], np.nan, arr)))
    vmax = np.nanpercentile(np.abs(panels[0][1]), 99)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#d9d8d4")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, (title, arr) in zip(axes, panels):
        im = ax.imshow(arr, aspect="auto", origin="lower", cmap=cmap, vmin=-vmax, vmax=vmax,
                       extent=[0, 10, 0, 4] if arr.shape[0] <= 400 else None)
        ax.set_title(title, loc="left")
        ax.set_xlabel("z / σ")
    axes[0].set_ylabel("t / τ")
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.01)
    cb.set_label("f_sup  (ε/σ)")
    fig.suptitle("3a: superadiabatic force per particle  (gray: ρ < 0.05, wall)", x=0.01, y=1.04, ha="left", fontsize=17)
    path = os.path.join(OUT, "fsup_map_3a.png")
    fig.savefig(path, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path}; shapes {[p[1].shape for p in panels]}")


def hard_figure(pot):
    """Density RMSE vs time on a hard potential (dt 5e-5): PCM-only vs label models; x = blow-up."""
    m = X.load(os.path.join(paths.DDFT_ROOT, HARD))
    d = m["defaults"]
    target = f"{pot}_trueT"
    md = paths.md_dir(target)
    runs = [("PCM only", None, C_PCM, "-"), (f"labels ({pot}, sampled)", f"T2/{pot}_labels_min", C_RHO, "-"),
            (f"labels ({pot}, inverted)", f"T2/{pot}_labels_inverted_min", C_V, "-"),
            ("labels, clipped |f| ≤ 5", f"T2/{pot}_labels_inverted_min_clip5", C_4, "--"),
            ("zero-shot joint 4 (labels)", "T2/joint4_labels_min", C_3, "--")]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for lab, model, col, ls in runs:
        e = X.Evaluation(model, target, d["gamma"], d["dt"], d["t_range"])
        if not X.is_done(e, m):
            continue
        t, r, _ = per_frame_rmse(e.out_dir(d), md, md_velocity=d["md_velocity"])
        stop = X.stop_reason(e.out_dir(d))
        ax.plot(t, r, color=col, ls=ls, lw=2.2, label=lab + (f"  (diverged at {t[-1]:.2f}τ)" if stop == "diverged" else ""))
        if stop == "diverged":
            ax.plot(t[-1], r[-1], "x", color=col, ms=14, mew=3)
    ax.set_xlabel("t / τ")
    ax.set_xlim(0, 4)
    ax.set_ylim(bottom=0)
    ax.yaxis.grid(True, color=GRID)
    ax.set_title(f"{pot} (500 trials, dt 5e-5): density RMSE vs MD", loc="left")
    ax.legend(frameon=False, fontsize=12)
    fig.tight_layout()
    path = os.path.join(OUT, f"hard_{pot}.png")
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print(f"  wrote {path}")


def dt_figure():
    """PCM-only on 3b and 3d at dt 1e-4 (blows up) vs 5e-5 (figures_extra of the hard manifest, same MD per pair)."""
    m = X.load(os.path.join(paths.DDFT_ROOT, HARD))
    d = m["defaults"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    for ax, pot in zip(axes, ["3b", "3d"]):
        target = f"{pot}_trueT"
        for dt, col, ls in [(5e-5, C_RHO, "-"), (1e-4, C_V, "--")]:
            e = X.Evaluation(None, target, d["gamma"], dt, d["t_range"])
            if not X.is_done(e, m):
                print(f"  dt: missing {e.name(d)}")
                continue
            out = e.out_dir(d)
            t, r, _ = per_frame_rmse(out, paths.md_dir(target), md_velocity=d["md_velocity"])
            div = X.stop_reason(out) == "diverged"
            ax.plot(t, r, color=col, ls=ls, lw=2.2, label=f"dt = {dt:g}" + (f"  (blows up at {t[-1]:.2f}τ)" if div else ""))
            if div:
                ax.plot(t[-1], r[-1], "x", color=col, ms=14, mew=3)
        ax.set_title(f"{pot}: PCM only, density RMSE vs MD", loc="left")
        ax.set_xlabel("t / τ")
        ax.set_xlim(0, 4)
        ax.set_ylim(bottom=0)
        ax.yaxis.grid(True, color=GRID)
        ax.legend(frameon=False, fontsize=12)
    fig.tight_layout()
    path = os.path.join(OUT, "dt_stability_3b_3d.png")
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print(f"  wrote {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", nargs="*", default=["bars", "rmse", "fsup", "hard", "dt"])
    p.add_argument("--figs", nargs="*", help="bar figure names (default: all)")
    p.add_argument("--refresh", action="store_true")
    p.add_argument("--out", default=OUT)
    a = p.parse_args()
    global OUT, CACHE
    OUT, CACHE = a.out, os.path.join(a.out, "values.json")
    os.makedirs(OUT, exist_ok=True)
    if "bars" in a.only:
        cache = load_cache()
        for name, title, rows in BARS:
            if a.figs and name not in a.figs:
                continue
            bar_figure(name, title, rows, cache, a.refresh)
            with open(CACHE, "w") as f:
                json.dump(cache, f, indent=1)
    if "rmse" in a.only:
        rmse_figure()
    if "fsup" in a.only:
        fsup_figure()
    if "hard" in a.only:
        hard_figure("3b")
        hard_figure("3d")
    if "dt" in a.only:
        dt_figure()


if __name__ == "__main__":
    main()

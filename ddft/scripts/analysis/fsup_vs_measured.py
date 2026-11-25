"""Learned f_sup vs the measured superadiabatic force (solver target from MD force sampling), per model.

Reads <analysis_dir>/superadiabatic_{3a,s1}_full_nets/summary.json (written by scripts/labels/superadiabatic_from_md.py
--nets ..., nets applied to the MD frames) and plots, for the early window 0-0.5 tau and the late window 1.5-4 tau:
  amplitude  = rms(net) / rms(target)   (1 = right strength)
  shape      = density-weighted correlation(net, target)
Output: <out>/fsup_vs_measured.png

Run from neural-ddft-pcm/ddft: python scripts/analysis/fsup_vs_measured.py --analysis_dir results/analysis --out results/figures
"""
import argparse, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

C_E2E, C_JOINT, C_LAB = "#2a78d6", "#1baf7a", "#6250d6"

MODELS = {
    "3a": [("T1/3a_full_min/", "e2e 3a, seed 42", C_E2E), ("T1/3a_full_min_seed43/", "e2e 3a, seed 43", C_E2E),
           ("T1/3a_full_min_seed44/", "e2e 3a, seed 44", C_E2E), ("T1/joint4_full_min/", "e2e joint 4, seed 42", C_JOINT),
           ("T1/joint4_full_min_seed43/", "e2e joint 4, seed 43", C_JOINT),
           ("T2/3a_full_labels_inverted_min/", "labels (inverted)", C_LAB)],
    "s1": [("T1/s1_full_min/", "e2e s1, seed 42", C_E2E), ("T1/s1_full_min_seed43/", "e2e s1, seed 43", C_E2E),
           ("T1/joint4_full_min/", "e2e joint 4, seed 42", C_JOINT), ("T1/joint4_full_min_seed43/", "e2e joint 4, seed 43", C_JOINT),
           ("T2/s1_full_labels_inverted_min/", "labels (inverted)", C_LAB)],
}
WINDOWS = [("0-0.5", "early (0–0.5 τ)"), ("1.5-4", "late (1.5–4 τ)")]


def find(summary, pattern):
    """Result of one net; pattern 'T1/3a_full_min/' matches a training run folder or a shipped checkpoint."""
    name = pattern.rstrip("/")
    keys = [k for k in summary if k.startswith("net ") and (f"/{name}/" in k or k.endswith(f"/{name}.ckpt") or k == f"net {name}.ckpt")]
    assert len(keys) == 1, (pattern, keys)
    return summary[keys[0]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis_dir", default="results/analysis")
    ap.add_argument("--out", default="results/figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    plt.rcParams.update({"font.size": 13})
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.5))
    for col, pot in enumerate(["3a", "s1"]):
        s = json.load(open(f"{a.analysis_dir}/superadiabatic_{pot}_full_nets/summary.json"))
        rows = [(lab, c, find(s, pat)) for pat, lab, c in MODELS[pot]]
        y = np.arange(len(rows))[::-1]
        for r, (metric, xlabel) in enumerate([("rms_ratio_to_target", "amplitude: rms(net) / rms(measured)"),
                                              ("corr_with_target", "shape: corr(net, measured)")]):
            ax = axes[r, col]
            h = 0.38
            for k, (win, wlab) in enumerate(WINDOWS):
                vals = [res[win][metric] for _, _, res in rows]
                ax.barh(y + (h / 2 if k == 0 else -h / 2), vals, height=h * 0.92,
                        color=[c for _, c, _ in rows], alpha=1.0 if k == 0 else 0.45,
                        label=wlab if (r == 0 and col == 0) else None)
                for yy, v in zip(y + (h / 2 if k == 0 else -h / 2), vals):
                    ax.text(v + 0.03, yy, f"{v:.2f}", va="center", fontsize=10, color="#444")
            if metric == "rms_ratio_to_target":
                ax.axvline(1.0, color="k", lw=1.2, ls="--")
            ax.set_yticks(y); ax.set_yticklabels([lab for lab, _, _ in rows])
            ax.set_xlabel(xlabel); ax.grid(axis="x", alpha=0.3)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0, col].set_title(f"{pot} (MD, 2000 trials)", fontweight="bold")
    axes[1, 0].set_xlim(0, 1.05); axes[1, 1].set_xlim(0, 1.05)
    lo = max(max(p.get_width() for p in axes[0, c].patches) for c in range(2))
    axes[0, 0].set_xlim(0, lo * 1.15); axes[0, 1].set_xlim(0, lo * 1.15)
    leg = fig.legend(loc="lower right", ncol=2, frameon=False, fontsize=11)
    for hnd in leg.legend_handles:
        hnd.set_color("#777")
    fig.suptitle("Learned f_sup vs measured superadiabatic force (nets applied to MD frames)", y=0.995)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    out = f"{a.out}/fsup_vs_measured.png"
    fig.savefig(out, dpi=170); plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()

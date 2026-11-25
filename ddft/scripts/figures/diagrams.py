"""Diagrams of the end-to-end training (rollout + curriculum) and of the solver (staggered grid + one time step).

Values taken from configs/final/inputs_3a_min.yaml (curriculum) and src/neural_ddft/physics/phiflow_pde.py (step order).
Run from neural-ddft-pcm/ddft: python scripts/figures/diagrams.py --out results/figures
Output: diagram_{training,curriculum,solver}.{png,svg}
"""
import argparse
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

OUT = "results/figures"
BLUE, ORANGE, GRAY, GREEN, INK, INK2 = "#2a78d6", "#eb6834", "#7a7974", "#1baf7a", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "mathtext.fontset": "dejavusans"})


def box(ax, x, y, w, h, text, ec, fc="white", fs=12, lw=1.8, ls="-", color=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                ec=ec, fc=fc, lw=lw, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color)


def arrow(ax, p, q, color=INK2, lw=1.8, ls="-", style="-|>", rad=0.0, ms=14):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=color, lw=lw,
                                 ls=ls, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def training():
    fig, ax = plt.subplots(figsize=(11, 5.6))
    ax.set_xlim(0, 11); ax.set_ylim(0, 5.6); ax.axis("off")

    # rollout row
    y, h, w = 2.55, 0.85, 1.55
    box(ax, 0.1, y, w, h, "MD frame\n" + r"$t_0$: $\rho,\ v$", INK, fs=12)
    xs = [2.75, 5.35, 8.55]
    labels = [r"$t_0+0.01\,\tau$", r"$t_0+0.02\,\tau$", r"$t_0+W\cdot0.01\,\tau$"]
    prev = 0.1 + w
    for i, (x, lab) in enumerate(zip(xs, labels)):
        if i == 2:
            ax.text((prev + x) / 2, y + h / 2, "· · ·", ha="center", va="center", fontsize=18, color=INK2)
        else:
            arrow(ax, (prev + 0.05, y + h / 2), (x - 0.05, y + h / 2))
            ax.text((prev + x) / 2, y + h + 0.12, "100 steps\n" + r"$dt=10^{-4}$", ha="center", va="bottom",
                    fontsize=10.5, color=INK2)
        box(ax, x, y, w, h, "prediction\n" + lab, BLUE, fc="#eaf2fc", fs=11.5)
        # MD target below + MSE link
        box(ax, x, 0.95, w, 0.75, "MD frame\n" + lab, GRAY, ls="--", fs=11, color=INK2)
        arrow(ax, (x + w / 2, y - 0.05), (x + w / 2, 1.75), color=GRAY, style="<|-|>", ms=11)
        ax.text(x + w / 2 + 0.08, (y + 1.7) / 2, "MSE", ha="left", va="center", fontsize=10.5, color=INK2)
        prev = x + w

    # loss
    box(ax, 6.3, 0.05, 4.6, 0.55, r"$L=\sum_{\mathrm{frames}}\ w_\rho\,\mathrm{MSE}(\rho)+w_v\,\mathrm{MSE}(v)$",
        INK, fc="#f4f4f2", fs=12)
    for x in xs:
        arrow(ax, (x + w / 2, 0.93), (min(max(x + w / 2, 6.5), 10.7), 0.62), color=GRAY, lw=1.2, ms=10)

    # what one solver step contains
    box(ax, 0.1, 4.45, 3.3, 0.95, "each step: PCM " + r"$f_{eq}$" + " (frozen)\n+ network " + r"$f_{sup}(\rho, v)$",
        INK2, fc="white", fs=11.5)
    arrow(ax, (1.75, 4.43), (3.5, 3.55), color=INK2, lw=1.2, ls=":", ms=10)

    # backprop
    arrow(ax, (10.85, 0.65), (9.4, 4.85), color=BLUE, lw=2.0, ls="--", rad=0.25)
    arrow(ax, (9.3, 4.95), (3.5, 4.95), color=BLUE, lw=2.0, ls="--")
    ax.text(6.4, 5.08, "gradient through all W × 100 solver steps (BPTT) → update network only",
            ha="center", va="bottom", fontsize=11.5, color=BLUE)

    fig.tight_layout(pad=0.2)
    save(fig, "diagram_training")

    # curriculum bar (separate, so it can be placed freely)
    fig, ax = plt.subplots(figsize=(11, 1.5))
    phases = [(1, "1e-3", "8"), (2, "5e-4", "8"), (5, "2e-4", "4"), (10, "1e-4", "2")]
    shades = ["#cfe0f6", "#9ec1ec", "#5f99e0", BLUE]
    for i, ((W, lr, bs), c) in enumerate(zip(phases, shades)):
        ax.add_patch(Rectangle((i * 20, 0), 19.6, 1, fc=c, ec="none"))
        ax.text(i * 20 + 9.8, 0.62, f"W = {W}", ha="center", va="center", fontsize=13, fontweight="bold",
                color="white" if i >= 2 else INK)
        ax.text(i * 20 + 9.8, 0.25, f"lr {lr} · batch {bs}", ha="center", va="center", fontsize=10.5,
                color="white" if i >= 2 else INK2)
    ax.set_xlim(0, 80); ax.set_ylim(0, 1)
    ax.set_yticks([]); ax.set_xticks([0, 20, 40, 60, 80]); ax.set_xlabel("epoch  (curriculum: longer rollouts later)")
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    fig.tight_layout(pad=0.2)
    save(fig, "diagram_curriculum")


def solver():
    fig, ax = plt.subplots(figsize=(11, 5.4))
    ax.set_xlim(0, 11); ax.set_ylim(0, 5.4); ax.axis("off")

    # staggered grid: 6 cells
    x0, cw, yb, ch = 1.0, 1.5, 3.2, 1.0
    for i in range(6):
        ax.add_patch(Rectangle((x0 + i * cw, yb), cw, ch, fc="#f7f7f5", ec=INK2, lw=1.3))
        ax.plot(x0 + (i + 0.5) * cw, yb + ch / 2, "o", ms=11, color=BLUE)
        ax.text(x0 + (i + 0.5) * cw, yb + ch / 2 - 0.3, r"$\rho_{%s}$" % (["i-2", "i-1", "i", "i+1", "i+2", "i+3"][i]),
                ha="center", va="center", fontsize=11, color=BLUE)
    for i in range(7):
        xf = x0 + i * cw
        arrow(ax, (xf - 0.28, yb + ch + 0.25), (xf + 0.28, yb + ch + 0.25), color=ORANGE, lw=2.2, ms=13)
        ax.plot([xf, xf], [yb + ch, yb + ch + 0.12], color=ORANGE, lw=1.2)
    ax.text(x0 + 2 * cw, yb + ch + 0.52, r"$v_{i-1/2}$", ha="center", fontsize=11, color=ORANGE)
    ax.text(x0 + 3 * cw, yb + ch + 0.52, r"$v_{i+1/2}$", ha="center", fontsize=11, color=ORANGE)
    # dz bracket
    ax.annotate("", (x0 + 2 * cw, yb - 0.15), (x0 + 3 * cw, yb - 0.15),
                arrowprops=dict(arrowstyle="<->", color=INK2, lw=1.2))
    ax.text(x0 + 2.5 * cw, yb - 0.38, r"$dz=\sigma/32$", ha="center", va="center", fontsize=11, color=INK2)
    ax.text(x0 + 6 * cw + 0.25, yb + ch / 2 + 0.25, r"$\rho$ at cell centres", fontsize=12, color=BLUE, va="center")
    ax.text(x0 + 6 * cw + 0.25, yb + ch / 2 - 0.25, r"$v$ at cell faces", fontsize=12, color=ORANGE, va="center")
    ax.text(0.1, yb + ch / 2, "z →", fontsize=12, color=INK2, va="center")

    # one time step
    ax.text(0.1, 2.45, "One time step  (dt = 10⁻⁴ τ, explicit):", fontsize=13, fontweight="bold", color=INK)
    steps = [
        ("1  continuity", r"$\rho \leftarrow \rho - dt\,\partial_z(\rho v + \mathrm{upwind\ flux})$", BLUE),
        ("2  advection", r"$v \leftarrow v$ traced back along the flow (semi-Lagrangian)", ORANGE),
        ("3  forces", r"$v \leftarrow v + dt\,[-kT\partial_z\ln\rho + f_{eq} + f_{sup} - \partial_z V - \gamma v"
                      r" + \frac{\eta}{\rho}\partial_z^2 v]$", ORANGE),
    ]
    for k, (lab, eq, c) in enumerate(steps):
        yy = 1.85 - k * 0.68
        ax.add_patch(FancyBboxPatch((0.1, yy - 0.26), 1.85, 0.52, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=c, ec="none", alpha=0.15))
        ax.text(0.2, yy, lab, fontsize=12, va="center", color=INK, fontweight="bold")
        ax.text(2.15, yy, eq, fontsize=13, va="center", color=INK)
    fig.tight_layout(pad=0.2)
    save(fig, "diagram_solver")


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=200, facecolor="white")
    plt.close(fig)
    print("wrote", name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=OUT)
    OUT = p.parse_args().out
    os.makedirs(OUT, exist_ok=True)
    training()
    solver()

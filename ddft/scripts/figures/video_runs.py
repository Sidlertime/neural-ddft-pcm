"""Animate density/velocity profiles of several evaluation runs against MD for one potential (H.264 MP4).
Run from neural-ddft-pcm/ddft (needs ffmpeg):
  python scripts/figures/video_runs.py --md <md_dir> --label 3a --out x.mp4 --runs <eval_dir>:Label:#color ...
scripts/figures/make_videos.sh renders the videos of the talk."""
import argparse, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from neural_ddft.utils.metrics import evaluate_single_prediction
p = argparse.ArgumentParser(); p.add_argument('--md'); p.add_argument('--label'); p.add_argument('--out')
p.add_argument('--runs', nargs='+'); p.add_argument('--title', default='')
p.add_argument('--md_velocity', default='velocity', help="'velocity' (v = J/n, correct) or 'current' (MD vz as stored, all runs before 2026-11-22)")
a_ = p.parse_args()
plt.rcParams.update({'font.size': 15, 'axes.spines.top': False, 'axes.spines.right': False,
                     'legend.frameon': False, 'font.family': 'serif', 'mathtext.fontset': 'cm'})
INK, GRID = '#2b2b2b', '#e4e4e0'
runs = []
for spec in a_.runs:
    path, lab, col = spec.split(':')
    r = evaluate_single_prediction(path, a_.md, is_ref_md=True, md_velocity=a_.md_velocity); runs.append((r, lab, col))
    er = np.sqrt(np.mean([m['mse'] for m in r['per_step_rho']])); ev = np.sqrt(np.mean([m['mse'] for m in r['per_step_v']]))
    print(f'{lab}: frames {len(r["times"])} t_end {r["times"][-1]:.2f} traj RMSE rho {er:.4f} v {ev:.4f}')
T = sorted(set.intersection(*[set(np.round(r['times'], 3)) for r, _, _ in runs]))
for r, _, _ in runs:   # keep only the common times, in order (frames are paired by time)
    idx = [int(np.argmin(np.abs(r['times'] - t))) for t in T]
    for k in ['times', 'p_rho', 'p_v', 't_rho', 't_v']: r[k] = np.asarray(r[k])[idx]
n = len(T); ref = runs[0][0]
def zgrid(r, k): x = r[k][0]; return np.linspace(0, 10, len(x), endpoint=False) + 5 / len(x)
fig, ax = plt.subplots(2, 1, figsize=(9.6, 8.0), sharex=True, dpi=200)
lines = []
for a, (k, yl) in zip(ax, [('rho', r'$\rho$ [$\sigma^{-3}$]'), ('v', r'$v$ [$\sigma/\tau$]')]):
    allv = np.concatenate([ref['t_' + k][:n].ravel()] + [r['p_' + k][:n].ravel() for r, _, _ in runs])
    lo, hi = np.percentile(allv, 0.1), np.percentile(allv, 99.9); pad = 0.08 * (hi - lo)
    a.set_ylim(lo - pad, hi + pad); a.set_xlim(0, 10); a.set_ylabel(yl); a.grid(True, color=GRID, lw=0.8)
    lm, = a.plot([], [], color=INK, lw=2.2, ls='--', label='MD')
    lp = [a.plot([], [], color=c, lw=2.4, label=lab)[0] for _, lab, c in runs]
    lines.append((k, lm, lp))
ax[1].axhline(0, color=INK, lw=0.6, alpha=0.4); ax[1].set_xlabel(r'$z$ [$\sigma$]')
nrow = 1 if len(runs) + 1 <= 3 else 2
ax[0].legend(loc='lower center', ncol=3, bbox_to_anchor=(0.5, 1.10), fontsize=14, handlelength=2.6)
ax[0].text(0.0, 1.02, a_.label, transform=ax[0].transAxes, ha='left', va='bottom', fontsize=17, weight='bold')
tt = ax[0].text(1.0, 1.02, '', transform=ax[0].transAxes, ha='right', va='bottom', fontsize=16)
fig.tight_layout(rect=(0, 0, 1, 0.93 if nrow == 1 else 0.89))
zmd = zgrid(ref, 't_rho')
def upd(i):
    for k, lm, lp in lines:
        lm.set_data(zgrid(ref, 't_' + k), ref['t_' + k][i])
        for l, (r, _, _) in zip(lp, runs): l.set_data(zgrid(r, 'p_' + k), r['p_' + k][i])
    tt.set_text(f'$t = {T[i]:.2f}\\,\\tau$'); return []
FuncAnimation(fig, upd, frames=list(range(n)) + [n - 1] * 30).save(a_.out, writer=FFMpegWriter(
    fps=30, codec='libx264', extra_args=['-pix_fmt', 'yuv420p', '-crf', '18']))
print('saved', a_.out)

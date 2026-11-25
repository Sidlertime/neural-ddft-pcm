"""Animated current/force split of a hybrid model: currents (MD, PCM-only, hybrid), superadiabatic current,
f_eq and f_sup, and the power of f_sup (negative = dissipative).
Run from neural-ddft-pcm/ddft:
  python scripts/figures/video_flux_split.py --md ../data/lj_data/ref_3a_full_langevin_01/avg_2000 \
      --pcm results/final/eval/baseline/3a_full --hybrid results/final/eval/T1/3a_full_min/3a_full --out flux_split_3a.mp4"""
import argparse, os, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from neural_ddft.utils.metrics import evaluate_single_prediction
p = argparse.ArgumentParser()
for k in ('md', 'pcm', 'hybrid', 'out'): p.add_argument('--' + k, required=True)
p.add_argument('--label', default='3a')
p.add_argument('--md_velocity', default='velocity', help="'velocity' (v = J/n) or 'current' (report data)")
a_ = p.parse_args()
OUT, md, EQ, HYB = a_.out, a_.md, a_.pcm, a_.hybrid
plt.rcParams.update({'font.size': 14, 'axes.spines.top': False, 'axes.spines.right': False,
                     'legend.frameon': False, 'font.family': 'serif', 'mathtext.fontset': 'cm'})
BLUE, ORANGE, INK, GRID, RED = '#2a78d6', '#eb6834', '#2b2b2b', '#e4e4e0', '#c03a2b'
eq = evaluate_single_prediction(EQ, md, is_ref_md=True, md_velocity=a_.md_velocity)
hy = evaluate_single_prediction(HYB, md, is_ref_md=True, md_velocity=a_.md_velocity)
n = min(len(eq['times']), len(hy['times'])); T = hy['times'][:n]; z = np.arange(320) / 32
J_md = hy['t_rho'][:n] * hy['t_v'][:n]; J_eq = eq['p_rho'][:n] * eq['p_v'][:n]; J_h = hy['p_rho'][:n] * hy['p_v'][:n]
J_sup = J_h - J_eq
feq = np.array([np.load(os.path.join(HYB, f'f_eq{t:06.3f}.npy')).ravel() for t in T])
fsup = np.array([np.load(os.path.join(HYB, f'f_sup{t:06.3f}.npy')).ravel() for t in T])
P = hy['p_rho'][:n] * fsup * hy['p_v'][:n]          # power density of f_sup
print('mean power', P.mean(), 'fraction of frames with negative total power', (P.sum(1) < 0).mean())
lim = lambda *a: np.percentile(np.abs(np.concatenate([x.ravel() for x in a])), 99.8) * 1.1
fig, ax = plt.subplots(2, 2, figsize=(16, 9), sharex=True, dpi=120)
def setup(a, ylim, yl, title):
    a.set_ylim(-ylim, ylim); a.set_xlim(0, 10); a.grid(True, color=GRID, lw=0.8); a.axhline(0, color=INK, lw=0.6, alpha=0.4)
    a.set_ylabel(yl); a.set_title(title, fontsize=15, loc='left')
setup(ax[0, 0], lim(J_md, J_eq, J_h), r'$J=\rho v$', 'Current')
setup(ax[1, 0], lim(J_sup), r'$J_\mathrm{sup}$', r'Superadiabatic current $J_\mathrm{sup}=J_\mathrm{hybrid}-J_\mathrm{PCM}$')
setup(ax[0, 1], lim(feq, feq + fsup), r'force [$\epsilon/\sigma$]', 'Internal force of the hybrid model')
setup(ax[1, 1], lim(P), r'$\rho\, f_\mathrm{sup}\, v$', r'Power of $f_\mathrm{sup}$ (negative = dissipative)')
l_md, = ax[0, 0].plot([], [], color=INK, ls='--', lw=2, label='MD')
l_eq, = ax[0, 0].plot([], [], color=ORANGE, lw=2.4, label=r'PCM only ($J_\mathrm{ad}$)')
l_h, = ax[0, 0].plot([], [], color=BLUE, lw=2.4, label='Hybrid')
l_js, = ax[1, 0].plot([], [], color=BLUE, lw=2.4)
l_fe, = ax[0, 1].plot([], [], color=ORANGE, lw=2.4, label=r'adiabatic $f_\mathrm{eq}$')
l_fs, = ax[0, 1].plot([], [], color=BLUE, lw=2.4, label=r'superadiabatic $f_\mathrm{sup}$')
l_ft, = ax[0, 1].plot([], [], color=INK, lw=1.6, ls='--', label='sum')
l_p, = ax[1, 1].plot([], [], color=RED, lw=2)
ax[0, 0].legend(loc='upper right', fontsize=12, ncol=3); ax[0, 1].legend(loc='upper right', fontsize=12, ncol=3)
for a in ax[1]: a.set_xlabel(r'$z$ [$\sigma$]')
ttl = fig.suptitle('', fontsize=17, x=0.5, y=0.99)
fig.tight_layout(rect=(0, 0, 1, 0.96))
fills = []
def upd(i):
    l_md.set_data(z, J_md[i]); l_eq.set_data(z, J_eq[i]); l_h.set_data(z, J_h[i]); l_js.set_data(z, J_sup[i])
    l_fe.set_data(z, feq[i]); l_fs.set_data(z, fsup[i]); l_ft.set_data(z, feq[i] + fsup[i]); l_p.set_data(z, P[i])
    for f in fills: f.remove()
    fills.clear()
    fills.append(ax[1, 0].fill_between(z, 0, J_sup[i], color=BLUE, alpha=0.25, lw=0))
    fills.append(ax[1, 1].fill_between(z, 0, P[i], where=P[i] < 0, color=RED, alpha=0.3, lw=0))
    ttl.set_text(f'{a_.label},  $t = {T[i]:.2f}\\,\\tau$')
    return []
frames = list(range(n)) + [n - 1] * 30
FuncAnimation(fig, upd, frames=frames).save(OUT, writer=FFMpegWriter(fps=30, codec='libx264',
    extra_args=['-pix_fmt', 'yuv420p', '-crf', '18']))
print('saved', OUT)

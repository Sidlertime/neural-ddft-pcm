"""Map a vector-force superadiabatic net into the power-functional (PFT) domain and compare with a PFT net.

PFT: rho(z) f_sup(z) = - dP_exc/dv(z)  (P_exc a scalar functional of rho, v).
1. Integrability: if f_sup comes from some P_exc, the Jacobian J(z, z') = d(rho f_sup)(z)/dv(z') is a Hessian, i.e.
   symmetric. Asymmetry a = |J - J^T| / |J + J^T| (Frobenius) measures how far the learned force is from any PFT force.
2. Reverse map (line integral along v -> lambda v, lambda in [0, 1], valid for the symmetric part):
       P_exc[rho, v] = - int_0^1 dlam  sum_z dz rho(z) f_sup[rho, lam v](z) v(z)
   and the dissipated power D = - sum_z dz rho f_sup v (for a force linear in v: P = D / 2).
3. For a PFT net (PowerFunctionalNet, f = -(dP/dv)/rho as in the solver), the same quantities, plus the force
   agreement between both nets on the same MD frames.

Run from neural-ddft-pcm/ddft:
  python scripts/labels/pft_domain_analysis.py --md ../data/lj_data/ref_3a_full_langevin_01/avg_2000 \
      --sup results/corrected_eta0912/train/T2/3a_full_labels_inverted_min/checkpoints/final.ckpt \
      [--pft results/corrected_eta0912/train/PFT/3a_full_inverted/checkpoints/final.ckpt] --out <dir>
"""
import argparse, json, os, sys
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import superadiabatic_from_md as S
from neural_ddft.models.model import SuperadiabaticNet
from neural_ddft.models.power_functional_net import PowerFunctionalNet


def load(path, cls):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = cls(channels=16, **{k: x for k, x in ck.items() if k.startswith("use_") and (cls is SuperadiabaticNet or k != "use_grad")})
    net.load_state_dict(ck["state_dict"]); net.eval()
    return net


def force_fn(net, kind, dx):
    """returns f(rho, v) -> f_sup (torch, differentiable in v), as the solver computes it."""
    def grad(x):
        return (torch.roll(x, -1, -1) - torch.roll(x, 1, -1)) / (2 * dx)
    if kind == "sup":
        return lambda rho, v: net(rho, v, grad(rho), grad(v))
    def f(rho, v):
        with torch.enable_grad():
            v_ = v if v.requires_grad else v.clone().requires_grad_(True)
            P = net(rho, v_, grad(rho), grad(v_))
            dPdv = torch.autograd.grad(P.sum(), v_, create_graph=True)[0]
        return -dPdv / torch.clamp(rho, min=1e-6)
    return f


def analyse(f, rho, v, dx, n_lam=16):
    rho_t = torch.tensor(rho, dtype=torch.float32)[None]
    v_t = torch.tensor(v, dtype=torch.float32)[None]
    J = torch.autograd.functional.jacobian(lambda vv: (rho_t * f(rho_t, vv))[0], v_t)[:, 0, :].detach().numpy()
    asym = np.linalg.norm(J - J.T) / max(np.linalg.norm(J + J.T), 1e-12)
    lams = (np.arange(n_lam) + 0.5) / n_lam
    P = 0.0
    for lam in lams:
        fl = f(rho_t, lam * v_t).detach().numpy()[0]
        P += -np.sum(rho * fl * v) * dx / n_lam
    fsup = f(rho_t, v_t).detach().numpy()[0]
    D = -np.sum(rho * fsup * v) * dx
    return asym, P, D, fsup


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", required=True)
    ap.add_argument("--sup", required=True)
    ap.add_argument("--pft", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", default="2:400:10")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    raw, V, r = S.load(a.md)
    dx = r[1] - r[0]
    sm = {k: gaussian_filter1d(x, 3.0, axis=1, mode="wrap") for k, x in raw.items()}
    n = np.maximum(sm["n"], 1e-3); v = sm["vz"] / n
    idx = np.arange(400)[slice(*[int(x) for x in a.frames.split(":")])]
    times = (idx + 1) * S.DT_FRAME
    nets = {"vector-force net": force_fn(load(a.sup, SuperadiabaticNet), "sup", dx)}
    if a.pft:
        nets["PFT net"] = force_fn(load(a.pft, PowerFunctionalNet), "pft", dx)
    res = {name: {"t": times.tolist(), "asym": [], "P": [], "D": []} for name in nets}
    forces = {name: [] for name in nets}
    for k in idx:
        for name, f in nets.items():
            asym, P, D, fs = analyse(f, n[k], v[k], dx)
            res[name]["asym"].append(float(asym)); res[name]["P"].append(float(P)); res[name]["D"].append(float(D))
            forces[name].append(fs)
    summary = {}
    for name in nets:
        A = np.array(res[name]["asym"]); P = np.array(res[name]["P"]); D = np.array(res[name]["D"])
        summary[name] = {"asym_median": float(np.median(A)), "asym_max": float(A.max()),
                         "P_over_D_median": float(np.median(P / np.where(abs(D) > 1e-9, D, np.nan)))}
    if a.pft:
        fa, fb = np.array(forces["vector-force net"]), np.array(forces["PFT net"])
        w = n[idx]
        summary["force agreement"] = {"corr": float(np.corrcoef(fa.ravel(), fb.ravel())[0, 1]),
                                      "rel_rmse": float(np.sqrt(np.sum(w * (fa - fb) ** 2) / np.sum(w * fa ** 2)))}
    json.dump({"summary": summary, "per_frame": res}, open(f"{a.out}/pft_domain.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name, c in zip(nets, ["#2a78d6", "#1a9e77"]):
        ax[0].plot(times, res[name]["P"], color=c, label=f"{name}: P_exc (line integral)")
        ax[0].plot(times, np.array(res[name]["D"]) / 2, color=c, ls="--", label=f"{name}: D/2")
        ax[1].plot(times, res[name]["asym"], color=c, label=name)
    ax[0].set_xlabel(r"$t$ [$\tau$]"); ax[0].set_ylabel(r"$P_\mathrm{exc}$"); ax[0].legend(fontsize=8)
    ax[1].set_xlabel(r"$t$ [$\tau$]"); ax[1].set_ylabel("Jacobian asymmetry"); ax[1].set_yscale("log"); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{a.out}/pft_domain.png", dpi=150)


if __name__ == "__main__":
    main()

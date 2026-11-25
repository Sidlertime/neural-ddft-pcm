"""Train a SuperadiabaticNet (or PowerFunctionalNet) directly on force labels
(no solver, no backprop through time), then evaluate it like any other model (rollout with the solver).

Label = the force the solver's f_sup has to supply (see superadiabatic_from_md.py):
    f_sup^solver = F_int/n - f_eq[rho] - (eta/rho) d2v - (1/n) dz(n (T_z - kT)),   f_eq with the kT factor
or, with --labels inverted, the inversion of the solver momentum equation from rho, v only.
Inputs are built from the MD frames like in the solver (v = J/n, history from the time derivative).
Loss: density-weighted MSE  sum rho (f_net - label)^2 / sum rho.

Run from neural-ddft-pcm/ddft, e.g.
  python scripts/labels/train_label_supervised.py --md ../data/lj_data/ref_3a_full_langevin_01/avg_2000 \
      --labels inverted --model_kwargs '{"use_grad": false}' --out results/corrected_eta0912/train/T2/3a_full_labels_inverted_min
In practice scripts/reproduce/train.py calls it with the arguments listed in experiments/final.yaml.
"""
import argparse, json, os, sys
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import superadiabatic_from_md as S
from neural_ddft.models.factory import _load_base_model
from neural_ddft.models.model import SuperadiabaticNet, CONFIG_FLAGS


def labels_and_inputs(md, eta, sigma_z=3.0, sigma_v=8.0, sigma_t=2.0, which="measured"):
    raw, V, r = S.load(md)
    dx = r[1] - r[0]
    sm = {k: gaussian_filter1d(v, sigma_z, axis=1, mode="wrap") for k, v in raw.items()}
    n, J, Fint, kzz = sm["n"], sm["vz"], sm["fz_int"], sm["kzz"]
    nn_ = np.maximum(n, 1e-3)
    v = J / nn_
    Tz = (kzz - S.M * n * v ** 2) / nn_
    base = _load_base_model("models/c2_dz32.ckpt", dx, "cpu").eval()
    f_eq = S.f_eq_of(n, base, dx)                       # includes kT (S.PCM_SCALE)
    v_s = gaussian_filter1d(raw["vz"], sigma_v, axis=1, mode="wrap") / np.maximum(
        gaussian_filter1d(raw["n"], sigma_v, axis=1, mode="wrap"), 1e-3)
    smooth_t = (lambda x: gaussian_filter1d(x, sigma_t, axis=0, mode="nearest")) if sigma_t > 0 else (lambda x: x)
    nt, vt, vt_s = smooth_t(n), smooth_t(v), smooth_t(v_s)
    if which == "measured":
        lab = Fint / nn_ - f_eq - eta / nn_ * S.d2z(v_s, dx) - S.dz(n * (Tz - S.KT), dx) / nn_
    else:
        lab = (S.M * (S.dt(vt) + vt * S.dz(vt, dx) + S.GAMMA * vt) + S.KT * S.dz(nt, dx) / np.maximum(nt, 1e-3)
               + S.dz(np.broadcast_to(V, nt.shape), dx) - eta / np.maximum(nt, 1e-3) * S.d2z(vt_s, dx) - S.f_eq_of(nt, base, dx))
    inp = dict(rho=n, v=v, grad_rho=S.dz(n, dx), grad_v=S.dz(v, dx), v_ext=np.broadcast_to(V, n.shape),
               dvdt=S.dt(vt), dndt=S.dt(nt))
    return inp, lab, dx


def net_inputs(net, inp, idx, gamma, eta):
    t = lambda x: torch.tensor(np.ascontiguousarray(x[idx]), dtype=torch.float32)
    kw = {}
    if net.use_vext: kw["v_ext"] = t(inp["v_ext"])
    if net.use_rho_prev: kw["rho_prev"] = t(inp["rho"] - S.DT_SOLVER * inp["dndt"])
    if net.use_v_prev: kw["v_prev"] = t(inp["v"] - S.DT_SOLVER * inp["dvdt"])
    if net.use_accel: kw["accel"] = t(inp["dvdt"])
    if net.use_gamma: kw["gamma"] = torch.full_like(t(inp["rho"]), gamma)
    if net.use_eta: kw["eta"] = torch.full_like(t(inp["rho"]), eta)
    return (t(inp["rho"]), t(inp["v"]), t(inp["grad_rho"]), t(inp["grad_v"])), kw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model_kwargs", default="{}")
    ap.add_argument("--labels", choices=["measured", "inverted"], default="measured")
    ap.add_argument("--eta", type=float, default=0.9121, help="shear viscosity (Green-Kubo at T = 2)")
    ap.add_argument("--gamma", type=float, default=0.1)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--edge", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sigma_z", type=float, default=3.0, help="Gaussian smoothing of the MD fields in z (grid points)")
    ap.add_argument("--sigma_t", type=float, default=2.0, help="Gaussian smoothing in t (frames) for time derivatives; 0 = none")
    ap.add_argument("--arch", choices=["sup", "pft"], default="sup",
                    help="sup: SuperadiabaticNet (force output); pft: PowerFunctionalNet, f_sup = -(dP/dv)/rho as in "
                         "force_factory.get_hybrid_power_force (evaluate with model_mode hybrid_power)")
    ap.add_argument("--label_clip", type=float, default=None,
                    help="clip the labels to [-c, c] (tames the very large superadiabatic forces at low density, e.g. 3b)")
    ap.add_argument("--export_labels", default=None,
                    help="only write the labels and inputs of all --md runs to this .npz (for the mixed loss of train_phiflow.py) and exit")
    a = ap.parse_args()
    if a.export_labels:
        data = [labels_and_inputs(md, a.eta, sigma_z=a.sigma_z, sigma_t=a.sigma_t, which=a.labels) for md in a.md]
        X = data[0][0]["rho"].shape[1]
        w_edge = np.ones(X); w_edge[:a.edge] = 0; w_edge[-a.edge:] = 0
        cat = lambda key: np.concatenate([np.asarray(inp[key], dtype=np.float32) for inp, _, _ in data])
        np.savez(a.export_labels, rho=cat("rho"), v=cat("v"), grad_rho=cat("grad_rho"), grad_v=cat("grad_v"),
                 v_ext=cat("v_ext"), label=np.concatenate([lab for _, lab, _ in data]).astype(np.float32),
                 weight=(cat("rho") * w_edge).astype(np.float32))
        print("wrote", a.export_labels, "frames:", cat("rho").shape)
        return
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    os.makedirs(f"{a.out}/checkpoints", exist_ok=True)

    data = [labels_and_inputs(md, a.eta, sigma_z=a.sigma_z, sigma_t=a.sigma_t, which=a.labels) for md in a.md]
    if a.label_clip:
        data = [(inp, np.clip(lab, -a.label_clip, a.label_clip), dx) for inp, lab, dx in data]
    if a.arch == "pft":
        from neural_ddft.models.power_functional_net import PowerFunctionalNet, CONFIG_FLAGS as PFT_FLAGS
        kw_ = {k: v for k, v in json.loads(a.model_kwargs).items() if k != "use_grad"}
        net = PowerFunctionalNet(channels=16, **kw_)
    else:
        net = SuperadiabaticNet(channels=16, **json.loads(a.model_kwargs))

    def predict(args_, kw, train):
        if a.arch == "sup":
            return net(*args_, **kw)
        rho, v, grad_rho, _ = args_
        v = v.clone().requires_grad_(True)
        grad_v = (torch.roll(v, -1, -1) - torch.roll(v, 1, -1)) / (2 * dx0)   # as in the solver wrapper
        with torch.enable_grad():
            P = net(rho, v, grad_rho, grad_v, **kw)
            dPdv = torch.autograd.grad(P.sum(), v, create_graph=train)[0]
        return -dPdv / torch.clamp(rho, min=1e-6)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    T = data[0][0]["rho"].shape[0]
    X = data[0][0]["rho"].shape[1]
    dx0 = data[0][2]
    w_edge = torch.ones(X); w_edge[:a.edge] = 0; w_edge[-a.edge:] = 0
    val = np.arange(T) % 5 == 4                       # every 5th frame held out
    log = []
    best_val, best_state, best_step = np.inf, None, -1
    for step in range(a.steps + 1):
        tot, totv = 0.0, 0.0
        opt.zero_grad()
        for inp, lab, dx in data:
            for split, idx in (("train", np.where(~val)[0]), ("val", np.where(val)[0])):
                args_, kw = net_inputs(net, inp, idx, a.gamma, a.eta)
                with torch.set_grad_enabled(split == "train"):
                    f = predict(args_, kw, split == "train")
                    rho = args_[0] * w_edge
                    loss = (rho * (f - torch.tensor(lab[idx], dtype=torch.float32)) ** 2).sum() / rho.sum()
                if split == "train":
                    loss.backward(); tot += loss.item()
                else:
                    totv += loss.item()
        grads_ok = all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
        if np.isfinite(tot) and grads_ok:   # skip a non-finite step instead of poisoning the weights (PFT double backward)
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
            opt.step()
        sched.step()
        if np.isfinite(totv) and totv < best_val:   # keep the best held-out state (the PFT net overfits)
            best_val, best_state, best_step = totv, {k: x.detach().clone() for k, x in net.state_dict().items()}, step
        if step % 250 == 0:
            ref = np.mean([np.sum(inp["rho"][:, a.edge:-a.edge] * lab[:, a.edge:-a.edge] ** 2) / np.sum(inp["rho"][:, a.edge:-a.edge]) for inp, lab, _ in data])
            log.append({"step": step, "train": tot / len(data), "val": totv / len(data), "label_ms": ref})
            print(f"step {step:5d}  train {tot / len(data):.4e}  val {totv / len(data):.4e}  (label mean square {ref:.4e})", flush=True)
    flags = PFT_FLAGS if a.arch == "pft" else CONFIG_FLAGS
    if best_state is not None:
        net.load_state_dict(best_state)
        print(f"using the best held-out state (step {best_step}, val {best_val / len(data):.4e})")
    ck = {"state_dict": net.state_dict(), **{f: getattr(net, f) for f in flags if hasattr(net, f)}}
    torch.save(ck, f"{a.out}/checkpoints/final.ckpt")
    json.dump({"args": vars(a), "log": log}, open(f"{a.out}/train_summary.json", "w"), indent=1)
    print("saved", f"{a.out}/checkpoints/final.ckpt")


if __name__ == "__main__":
    main()

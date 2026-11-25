"""Fine-tune the Zimmermann et al. (2024) neural force functional on our corrected MD.

Like the paper: the network maps rho and v = (0, 0, v_z) in a window of half-width 2.8 sigma at 0.01 sigma resolution
(561 bins) to the FULL internal force f_int at the window centre (no PCM). Labels: the measured per-particle internal
force F_int/n from force sampling. Our 320-bin profiles (10 sigma box) are smoothed (sigma 3 bins, as for our labels)
and resampled periodically (Fourier) to 1000 bins; windows are cut on the fly on the GPU.
Loss: rho-weighted MSE. Every 5th frame is held out; the best held-out state is saved.

Run from neural-ddft-pcm/ddft:
  python scripts/labels/train_zimmermann_labels.py --md ../data/lj_data/ref_3a_full_langevin_01/avg_2000 ... --out results/corrected_eta0912/train/Z1/joint4
"""
import argparse, json, os, sys
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import superadiabatic_from_md as S
from zimmermann_static_check import fourier_resample, N_Z, HALF
from neural_ddft.models.zimmermann_net import ZimmermannNet


def prepare(md):
    raw, V, r = S.load(md)
    sm = {k: gaussian_filter1d(x, 3.0, axis=1, mode="wrap") for k, x in raw.items()}
    n = np.maximum(sm["n"], 1e-3)
    v = sm["vz"] / n
    f = sm["fz_int"] / n
    return fourier_resample(n, N_Z), fourier_resample(v, N_Z), fourier_resample(f, N_Z)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default="models/zimmermann_pytorch.pt", help="'none' for a fresh network")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    os.makedirs(f"{a.out}/checkpoints", exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ns, vs, fs = zip(*[prepare(md) for md in a.md])
    n = torch.tensor(np.stack(ns), dtype=torch.float32, device=dev)   # (P, T, 1000)
    v = torch.tensor(np.stack(vs), dtype=torch.float32, device=dev)
    f = torch.tensor(np.stack(fs), dtype=torch.float32, device=dev)
    P, T, Z = n.shape
    x = torch.stack([n, 0 * v, 0 * v, v], dim=2)                        # (P, T, 4, 1000)
    xp = torch.cat([x[..., -HALF:], x, x[..., :HALF]], dim=-1)          # periodic padding -> (P, T, 4, 1560)
    offs = torch.arange(2 * HALF + 1, device=dev)
    frames = np.arange(T)
    tr_t, va_t = frames[frames % 5 != 4], frames[frames % 5 == 4]

    net = ZimmermannNet().to(dev)
    if a.init != "none":
        net.load_state_dict(torch.load(a.init, map_location=dev))
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)

    tr_t = torch.tensor(tr_t, device=dev); va_t = torch.tensor(va_t, device=dev)

    def batch(tset, bs, gen=None):
        p = torch.randint(0, P, (bs,), device=dev, generator=gen)
        t = tset[torch.randint(0, len(tset), (bs,), device=dev, generator=gen)]
        z = torch.randint(0, Z, (bs,), device=dev, generator=gen)
        win = xp[p, t]                                                     # (bs, 4, 1560)
        idx = (z[:, None] + offs[None, :])[:, None, :].expand(-1, 4, -1)   # padded index z..z+560 = original z-280..z+280
        return torch.gather(win, 2, idx), f[p, t, z], n[p, t, z]

    def loss_of(xb, fb, wb):
        pred = net(xb)[:, 2]
        return (wb * (pred - fb) ** 2).sum() / wb.sum()

    best, best_state, log = np.inf, None, []
    for step in range(a.steps + 1):
        net.train()
        xb, fb, wb = batch(tr_t, a.batch)
        loss = loss_of(xb, fb, wb)
        opt.zero_grad(); loss.backward()
        if torch.isfinite(loss):
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        sched.step()
        if step % 500 == 0:
            net.eval()
            with torch.no_grad():
                g = torch.Generator(device=dev); g.manual_seed(1234)   # the same validation sample every time
                vl = np.mean([loss_of(*batch(va_t, 2048, g)).item() for _ in range(4)])
            if vl < best:
                best, best_state = vl, {k: x_.detach().clone() for k, x_ in net.state_dict().items()}
            log.append({"step": step, "train": loss.item(), "val": float(vl)})
            print(f"step {step:6d}  train {loss.item():.4e}  val {vl:.4e}", flush=True)
    net.load_state_dict(best_state)
    torch.save(net.state_dict(), f"{a.out}/checkpoints/final.pt")
    json.dump({"args": vars(a), "log": log, "best_val": best}, open(f"{a.out}/train_summary.json", "w"), indent=1)
    print("saved", f"{a.out}/checkpoints/final.pt", "best val", best)


if __name__ == "__main__":
    main()

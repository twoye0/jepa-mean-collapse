"""Exp06: shell game with LeJEPA + SIGReg.

A ball sits under one of three cups. Each action swaps two cups. The encoder maps the
one-hot ball position to a latent z; the predictor rolls z forward from actions alone.

Two failure modes are separated:
  1. encoder collapse   z_0, z_1, z_2 -> the same point      (distance between them -> 0)
  2. mean collapse      predicted z_k -> mean of z_0..z_2      (accuracy -> 1/3 as k grows)

Train with rollouts of K=8, evaluate up to K=32, for several SIGReg weights lambda.
"""
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = 2                      # latent dim (2 so it can be plotted)
K_TRAIN = 8                # rollout length during training
K_EVAL = 32                # rollout length at evaluation
STEPS = 3000
LAMS = [0.0, 1.0, 10.0, 100.0]
SEED = 0
OUT = "results"

torch.set_num_threads(1)  # the networks are tiny; extra threads only add overhead

# swap(1,2), swap(2,3), swap(1,3) as 3x3 permutation matrices
P = torch.tensor([
    [[0, 1, 0], [1, 0, 0], [0, 0, 1]],
    [[1, 0, 0], [0, 0, 1], [0, 1, 0]],
    [[0, 0, 1], [0, 1, 0], [1, 0, 0]],
], dtype=torch.float32)


def make_data(B, K):
    pos = torch.randint(0, 3, (B,))
    x = [F.one_hot(pos, 3).float()]
    aid = torch.randint(0, 3, (B, K))
    for k in range(K):
        x.append(torch.einsum("bij,bj->bi", P[aid[:, k]], x[-1]))  # x_{k+1} = P_a x_k
    x = torch.stack(x, dim=1)          # (B, K+1, 3)
    a = F.one_hot(aid, 3).float()      # (B, K, 3)
    return x, a


def make_models():
    f = nn.Sequential(nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, d))
    g = nn.Sequential(nn.Linear(d + 3, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, d))
    return f, g


def rollout(g, z0, a):
    zhat, z = [], z0
    for k in range(a.shape[1]):
        z = g(torch.cat([z, a[:, k]], dim=-1))
        zhat.append(z)
    return torch.stack(zhat, dim=1)    # (B, K, d)


def sigreg(z, n_proj=128):
    """Epps-Pulley style test: characteristic function of random 1D projections vs N(0,1)."""
    dirs = torch.randn(z.shape[1], n_proj)
    dirs = dirs / dirs.norm(dim=0)
    p = z @ dirs
    t = torch.linspace(-5, 5, 17)
    tp = p.unsqueeze(-1) * t
    re = torch.cos(tp).mean(0)
    im = torch.sin(tp).mean(0)
    target = torch.exp(-0.5 * t ** 2)
    err = ((re - target) ** 2 + im ** 2) * target
    return err.mean()


def train(lam, steps=STEPS, K=K_TRAIN, B=256):
    f, g = make_models()
    opt = torch.optim.Adam(list(f.parameters()) + list(g.parameters()), lr=1e-3)
    steps_log, dist_log = [], []
    for s in range(steps + 1):
        x, a = make_data(B, K)
        z = f(x)                                   # gradient also flows into the target
        zhat = rollout(g, z[:, 0], a)
        L_align = ((zhat - z[:, 1:]) ** 2).sum(-1).mean()
        L_sig = sigreg(z.reshape(-1, d))
        loss = L_align + lam * L_sig
        if s % 50 == 0:
            with torch.no_grad():
                Z = f(torch.eye(3))
                dd = [(Z[0] - Z[1]).norm(), (Z[0] - Z[2]).norm(), (Z[1] - Z[2]).norm()]
                steps_log.append(s)
                dist_log.append(sum(dd).item() / 3)
            if s % 500 == 0:
                print(f"lam={lam} step={s} L_align={L_align.item():.4f} "
                      f"L_sig={L_sig.item():.4f} dist={dist_log[-1]:.4f}")
        opt.zero_grad()
        loss.backward()
        opt.step()
    return f, g, steps_log, dist_log


@torch.no_grad()
def evaluate(f, g, K=K_EVAL, B=2000):
    Z = f(torch.eye(3))
    zbar = Z.mean(0)
    x, a = make_data(B, K)
    pos = x.argmax(-1)
    zhat = rollout(g, f(x[:, 0]), a)
    dist = torch.cdist(zhat, Z.unsqueeze(0).expand(B, -1, -1))
    acc = (dist.argmin(-1) == pos[:, 1:]).float().mean(0)   # nearest cup = true cup
    d_mean = (zhat - zbar).norm(dim=-1).mean(0)             # distance to the mean latent
    return Z, zbar, zhat, acc, d_mean


def main():
    os.makedirs(f"{OUT}/figures", exist_ok=True)
    results = {}
    for lam in LAMS:
        torch.manual_seed(SEED)
        f, g, steps_log, dist_log = train(lam)
        out = evaluate(f, g)
        results[lam] = (steps_log, dist_log, out)
        Z, acc = out[0], out[3]
        print(f"[lam={lam}] d01={(Z[0]-Z[1]).norm():.3f} d02={(Z[0]-Z[2]).norm():.3f} "
              f"d12={(Z[1]-Z[2]).norm():.3f}  acc k=1 {acc[0]:.2f}  k=8 {acc[7]:.2f}  k=32 {acc[-1]:.2f}")

    torch.save({lam: {"steps": r[0], "dist": r[1], "acc": r[2][3], "d_mean": r[2][4]}
                for lam, r in results.items()}, f"{OUT}/exp06_shell_game.pt")

    ks = range(1, K_EVAL + 1)
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2), constrained_layout=True)
    for lam, (sl, dl, (Z, zbar, zhat, acc, d_mean)) in results.items():
        ax[0].plot(sl, dl, label=f"$\\lambda$={lam:g}")
        ax[1].plot(ks, acc.numpy(), label=f"$\\lambda$={lam:g}")
    ax[0].set_xlabel("train step"); ax[0].set_ylabel(r"mean $\|z_i - z_j\|$")
    ax[0].set_title("(a) encoder: distance between cups", loc="left", fontsize=9)
    ax[1].axhline(1 / 3, ls="--", c="gray", lw=0.8)
    ax[1].set_xlabel("rollout step k"); ax[1].set_ylabel("ball position accuracy")
    ax[1].set_title("(b) predictor: tracking from actions only", loc="left", fontsize=9)
    ax[1].legend(frameon=False, fontsize=8)

    Z, zbar, zhat, acc, d_mean = results[100.0][2]
    Z, zbar, zhat = Z.numpy(), zbar.numpy(), zhat.numpy()
    for k in range(K_EVAL):
        sc = ax[2].scatter(zhat[:100, k, 0], zhat[:100, k, 1], c=[k] * 100, vmin=0,
                           vmax=K_EVAL - 1, cmap="viridis", s=6)
    ax[2].scatter(Z[:, 0], Z[:, 1], c="red", marker="*", s=160, label=r"$z_0, z_1, z_2$")
    ax[2].scatter(zbar[0], zbar[1], c="black", marker="x", s=60, label=r"$\bar z$")
    fig.colorbar(sc, ax=ax[2], label="k")
    ax[2].set_title(r"(c) predicted $\hat z_k$, $\lambda$=100", loc="left", fontsize=9)
    ax[2].legend(frameon=False, fontsize=8, loc="best")
    for a_ in ax:
        a_.spines["top"].set_visible(False); a_.spines["right"].set_visible(False)
    fig.savefig(f"{OUT}/figures/exp06_shell_game.png", dpi=200)


if __name__ == "__main__":
    main()

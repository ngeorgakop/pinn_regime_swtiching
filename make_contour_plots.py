"""Contour comparison plots, FD | PINN | |PINN − FD|, for the SV, RS and generalized PINNs.

Evaluates each PINN at the FD grid nodes (no interpolation of the reference) and writes PNGs next to the other
validation outputs:
    validation_outputs_sv_mcfix_adam2k/sv_contours_xu_mu_v.png, sv_contours_xy_T.png
    validation_outputs_rs_mcfix_adam2k/rs_contours_xu.png
    validation_outputs_gen/gen_contours_xu_mu_v.png, gen_contours_xy_T.png

Usage:  python make_contour_plots.py
"""
import os
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

PD_LEVELS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.99]
ERR_MIN = 1e-5                                   # |err| floor of the log colour scale
ERR_LEVELS = np.logspace(np.log10(ERR_MIN), 0, 21)
x_eval_max = 2.5


class PINN(nn.Module):
    # Same architecture and buffers as the training notebooks. n_regimes = 1 with a single head matches the SV
    # notebook's `net`; n_regimes = 2 matches the RS / generalized trunk + heads. use_y selects the (x, u, y) input.
    def __init__(self, hidden_dim=64, n_hidden=4, n_regimes=2, use_y=True, shared_heads=True):
        super().__init__()
        self.use_y, self.shared_heads = use_y, shared_heads
        for name in ["x_mid", "x_half", "u_mid", "u_half"] + (["y_mid", "y_half"] if use_y else []):
            self.register_buffer(name, torch.tensor(0.0))
        layers = [nn.Linear(3 if use_y else 2, hidden_dim), nn.SiLU()]
        for _ in range(n_hidden - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.SiLU()]
        if shared_heads:
            self.trunk = nn.Sequential(*layers)
            self.heads = nn.ModuleList(
                [nn.Sequential(nn.Linear(hidden_dim, 1), nn.Sigmoid()) for _ in range(n_regimes)])
        else:
            self.net = nn.Sequential(*layers, nn.Linear(hidden_dim, 1), nn.Sigmoid())

    def forward(self, inp):
        cols = [(inp[:, 0:1] - self.x_mid) / self.x_half, (inp[:, 1:2] - self.u_mid) / self.u_half]
        if self.use_y:
            cols.append((inp[:, 2:3] - self.y_mid) / self.y_half)
        z = torch.cat(cols, dim=1)
        if not self.shared_heads:
            return self.net(z)
        h = self.trunk(z)
        return torch.cat([head(h) for head in self.heads], dim=1)


def load(path, **kw):
    m = PINN(**kw)
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return m.eval()


@torch.no_grad()
def predict(model, *grids):
    pts = np.column_stack([g.ravel() for g in grids])
    out = model(torch.tensor(pts, dtype=torch.float32)).numpy().astype(np.float64)
    return out.reshape(*grids[0].shape, -1)


def contour_rows(panels, xg, yg, xlab, ylab, title, fname):
    # panels: list of (row label, FD 2D, PINN 2D). Columns: FD | PINN | |PINN − FD| (log scale)
    fig, axes = plt.subplots(len(panels), 3, figsize=(16, 4.3 * len(panels) + 1.2), layout="constrained",
                             sharex=True, sharey=True, squeeze=False)
    for r, (lab, F, P) in enumerate(panels):
        for c, (Z, name) in enumerate([(F, "FD"), (P, "PINN")]):
            cf = axes[r, c].contourf(xg, yg, Z, levels=np.linspace(0, 1, 21), cmap="viridis")
            cs = axes[r, c].contour(xg, yg, Z, levels=PD_LEVELS, colors="white", linewidths=0.7)
            axes[r, c].clabel(cs, fmt="%g", fontsize=7)
            axes[r, c].set_title(f"{name}: {lab}" if lab else name)
        E = np.maximum(np.abs(P - F), ERR_MIN)
        ce = axes[r, 2].contourf(xg, yg, E, levels=ERR_LEVELS, cmap="magma_r", norm=LogNorm(ERR_MIN, 1.0),
                                 extend="both")
        ct = axes[r, 2].contour(xg, yg, E, levels=[1e-3, 1e-2], colors=["0.35", "k"], linewidths=0.9,
                                linestyles=[":", "--"])
        axes[r, 2].clabel(ct, fmt="%.0e", fontsize=7)
        axes[r, 2].set_title(f"|PINN − FD|: {lab} (1e-3 dotted, 1e-2 dashed)" if lab
                             else "|PINN − FD| (1e-3 dotted, 1e-2 dashed)")
        axes[r, 0].set_ylabel(ylab)
    for a in axes[-1]:
        a.set_xlabel(xlab)
    fig.colorbar(cf, ax=axes[:, :2], shrink=0.6, label="PD", location="bottom")
    fig.colorbar(ce, ax=axes[:, 2], shrink=0.9, label="|PINN − FD| (log scale)", location="bottom",
                 ticks=[1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1])
    fig.suptitle(title, fontsize=14)
    os.makedirs(os.path.dirname(fname), exist_ok=True)
    fig.savefig(fname, dpi=110)
    plt.close(fig)
    print("wrote", fname)


def sv():
    fd = np.load("fd_reference_sv_eval.npz")
    x, y, u, P = fd["x"], fd["y"], fd["u"], fd["pd"].astype(np.float64)        # pd[u, y, x]
    ix, iy = (x >= 0) & (x <= x_eval_max), y <= 0.2 + 1e-12
    x, y, P = x[ix], y[iy], P[:, iy][:, :, ix]
    mu_v = dict(zip(fd["param_names"], fd["params"]))["mu_v"]
    j = int(np.argmin(np.abs(y - mu_v)))
    m = load("model_sv_mcfix_adam2k.pt", n_regimes=1, use_y=True, shared_heads=False)
    out = "validation_outputs_sv_mcfix_adam2k"
    Xu, Uu = np.meshgrid(x, u)
    contour_rows([("", P[:, j], predict(m, Xu, Uu, np.full_like(Xu, y[j]))[..., 0])], x, u, "x", "u",
                 f"SV (pinn_pide_sv_mcfix_adam2k): Φ(x, u) at y = {y[j]:.4f} (≈ μ_v)",
                 f"{out}/sv_contours_xu_mu_v.png")
    Xy, Yy = np.meshgrid(x, y)
    contour_rows([("", P[-1], predict(m, Xy, np.full_like(Xy, u[-1]), Yy)[..., 0])], x, y, "x", "y",
                 "SV (pinn_pide_sv_mcfix_adam2k): Φ(x, y) at u = T", f"{out}/sv_contours_xy_T.png")


def rs():
    fd = np.load("fd_reference_rs.npz")
    x, u, P = fd["x"], fd["u"], fd["pd"].astype(np.float64)                     # pd[u, stage, x]
    ix = (x >= 0) & (x <= x_eval_max)
    x, P = x[ix], P[:, :, ix]
    names = list(fd["stage_names"])
    m = load("model_rs_mcfix_adam2k.pt", n_regimes=2, use_y=False)
    Xu, Uu = np.meshgrid(x, u)
    Pp = predict(m, Xu, Uu)
    contour_rows([(names[s], P[:, s], Pp[..., s]) for s in range(2)], x, u, "x", "u",
                 "RS (pinn_pide_regime_switching_mcfix_adam2k): Φ(x, u) per starting stage",
                 "validation_outputs_rs_mcfix_adam2k/rs_contours_xu.png")


def gen():
    fd = np.load("fd_reference_gen.npz")
    x, y, u, P = fd["x"], fd["y"], fd["u"], fd["pd"].astype(np.float64)        # pd[u, stage, y, x]
    ix, iy = (x >= 0) & (x <= x_eval_max), y <= 5.0 + 1e-12
    x, y, P = x[ix], y[iy], P[:, :, iy][:, :, :, ix]
    names = list(fd["stage_names"])
    mu_v = float(fd["cir"][1])
    j = int(np.argmin(np.abs(y - mu_v)))
    m = load("model_gen_mc_near.pt", n_regimes=2, use_y=True)
    out = "validation_outputs_gen"
    Xu, Uu = np.meshgrid(x, u)
    Pp = predict(m, Xu, Uu, np.full_like(Xu, y[j]))
    contour_rows([(names[s], P[:, s, j], Pp[..., s]) for s in range(2)], x, u, "x", "u",
                 f"Generalized (pinn_pide_generalized): Φ(x, u) at y = {y[j]:.2f} (≈ μ_v)",
                 f"{out}/gen_contours_xu_mu_v.png")
    Xy, Yy = np.meshgrid(x, y)
    Pp = predict(m, Xy, np.full_like(Xy, u[-1]), Yy)
    contour_rows([(names[s], P[-1, s], Pp[..., s]) for s in range(2)], x, y, "x", "y",
                 "Generalized (pinn_pide_generalized): Φ(x, y) at u = T", f"{out}/gen_contours_xy_T.png")


if __name__ == "__main__":
    sv()
    rs()
    gen()

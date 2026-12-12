"""Reference PD values for validating pinn_pide_generalized.ipynb.

Monte Carlo under the generalized model (regime switching with absorbing Stage 3,
CIR variance, compound-Poisson jumps). Same scheme as the notebook's
gen_jump_mc_vectorized, but with 100k paths and dt = 0.005 so the standard error
(<= 0.0016) and discretisation bias are well below the validation tolerance.

Writes mc_reference.csv with columns: stage, u, y, x, pd_mc, se_mc, floor.
Run time: a few minutes on a laptop. Edit GRID to add points.
"""
import numpy as np
import pandas as pd
from scipy.linalg import expm

# --- model parameters: must match cell 2 of the notebook ---
k_r = np.array([0.3, 0.2, 0.0]); theta_r = np.array([0.8, 0.5, 0.0]); sigma_r = np.array([0.3, 0.5, 0.0])
Q = np.array([[-0.5, 0.3, 0.2], [0.3, -0.6, 0.3], [0.0, 0.0, 0.0]]); R_default = 2
kappa_v, mu_v, xi = 1.0, 1.0, 1.0
mu_jump, sigma_jump, lam = -0.1, 0.05, 0.5
barrier = 0.0

N_SIM, DT, SEED = 100_000, 0.005, 1
GRID = dict(u=[0.1, 0.25, 0.5, 1.0], y=[0.5, 1.0, 3.0],
            x=[0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5], stage=[0, 1])

rng = np.random.default_rng(SEED)

def mc(x_0, r_0, y_0, T, n_sim=N_SIM, dt=DT):
    n_steps = max(int(np.ceil(T / dt)), 1); dt = T / n_steps
    P_cum = np.cumsum(expm(Q * dt), axis=1); n_states = Q.shape[0]
    x = np.full(n_sim, x_0, float); r = np.full(n_sim, r_0); y = np.full(n_sim, y_0, float)
    d = np.zeros(n_sim, bool); sq = np.sqrt(dt)
    for _ in range(n_steps):
        a = ~d; m = a.sum()
        if m == 0:
            break
        nj = rng.poisson(lam * dt, m)
        jt = np.where(nj > 0, nj * mu_jump + np.sqrt(nj) * sigma_jump * rng.standard_normal(m), 0.0)
        ra = r[a]; yp = np.maximum(y[a], 0.0); vol = sigma_r[ra] * np.sqrt(yp)
        x[a] += k_r[ra] * (theta_r[ra] - x[a]) * dt + vol * rng.standard_normal(m) * sq + jt
        y[a] += kappa_v * (mu_v - yp) * dt + xi * np.sqrt(yp) * rng.standard_normal(m) * sq
        hit = x[a] <= barrier + 0.5826 * vol * sq
        draw = rng.random(m)
        r[a] = np.minimum((draw[:, None] > P_cum[ra]).sum(axis=1), n_states - 1)
        d[a] = hit | (r[a] == R_default)
    return d.mean()

rows = []
for s in GRID["stage"]:
    for u in GRID["u"]:
        floor = expm(Q * u)[s, R_default]
        for y in GRID["y"]:
            for x in GRID["x"]:
                p = mc(x, s, y, u)
                rows.append(dict(stage=s + 1, u=u, y=y, x=x, pd_mc=p,
                                 se_mc=np.sqrt(p * (1 - p) / N_SIM), floor=floor))
                print(f"stage {s+1} u={u:<4} y={y:<3} x={x:<4} pd={p:.4f}", flush=True)

pd.DataFrame(rows).to_csv("mc_reference.csv", index=False)
print("wrote mc_reference.csv", len(rows), "rows")

# `pinn_pide_generalized.ipynb`: implementation reference

PINN for the PD under the generalized model of the thesis (eq. 3.7 / PIDE 3.56): regime switching (IFRS 9
stages, absorbing default) combined with CIR stochastic variance and compound-Poisson jumps. The companion file
`thesis_generalized_pide.md` holds the thesis equations. The code below is **verbatim** from the notebook,
with `print`, MLflow and plotting code removed.

## Overview

| Item | Implementation |
|---|---|
| Unknown | PD $\Psi_\rho(x,u,y) = 1 - \Phi$ (thesis $\Phi$ = survival), for live stages $\rho \in$ {Stage 1, Stage 2} |
| Default stage | Stage 3, absorbing; $\Psi_3 \equiv 1$ hard-coded (no network head) |
| Network | shared 4×64 SiLU trunk on normalised $(x,u,y)$ → one `Linear(64,1)+Sigmoid` head per live stage; 12,866 params; float32 |
| Residual | per stage: $\partial_u\Psi_\rho - [k_\rho(\theta_\rho-x)\Psi_x + \kappa_v(\mu_v-y)\Psi_y + \tfrac12\sigma_\rho^2 y\Psi_{xx} + \tfrac12\xi^2 y\Psi_{yy} + \sum_j q_{\rho j}\Psi_j + \text{jump}]$ |
| Coupling | `Phi_all @ Q[:2].T` with $\Psi_3 = 1$ appended (valid because each row of $Q$ sums to 0) |
| Jump term | `torch.trapz` over 200 nodes in $\mu_J \pm 5\sigma_J$, weights $\lambda\,\mathcal N(z;\mu_J,\sigma_J)$; network queried at $(x+z,u,y)$, no masking below the barrier |
| Loss | $\sum_\rho \text{MSE}_{\text{int}} + 0.1\sum_\rho \text{MSE}_{\text{bc}} + \sum_\rho \text{MSE}_{\text{mc}}$ (each MC point supervises the head of its starting stage) |
| Conditions | $\Psi = 1$ on $x \in [-1.5,0]$; $\Psi = 0$ at $u = 0$, $x > 0$ (+400 pts at $(0,0)$ with target 1); $\Psi = [e^{Qu}]_{\rho,3}$ on $x \in [2, 2.5]$; **no** condition at $y = 0$ or $y = y_{\max}$ |
| MC targets | 250 pts × 4000 paths, $dt = 0.01$ (ceil); Euler asset step with vol $\sigma_R\sqrt{Y^+}$; full-truncation CIR; stage step from $e^{Q dt}$; default = barrier hit (Broadie–Glasserman shift) or entry to Stage 3 |
| Training | Adam 2000 epochs (lr 2e-3, grad clip 1.0, best state kept) → SSBroyden (scimba 1.4.0, `method="ssbroyden"`, 2000 iterations, strong Wolfe line search, `lr=1.0`) on the same fixed points |
| Data | `RANDOM_DATA = True`: points are resampled every run (no fixed seed for the point sets) |

## 1. Parameters (cell 2)

```python
# --- Physical parameters (generalized model, thesis eq. 3.7 / PIDE 3.56) ---
#   dG = k_R (theta_R - G) du + sigma_R sqrt(Y) dB + jumps,   dY = kappa_v (mu_v - Y) du + xi sqrt(Y) dW,  B ⟂ W
# Stage parameters from thesis Example 4.5.3 (as in pinn_pide_regime_switching).
# Regimes are the IFRS 9 stages: index 0 = Stage 1, 1 = Stage 2, 2 = Stage 3 (default, absorbing).
stage_names = ["Stage 1", "Stage 2", "Stage 3"]
k_r     = np.array([0.3, 0.2, 0.0])   # mean-reversion speed per stage
theta_r = np.array([0.8, 0.5, 0.0])   # mean-reversion level per stage
sigma_r = np.array([0.3, 0.5, 0.0])   # volatility scale per stage (Stage 3 values are never used)

# --- Variance process (CIR), normalised to E[Y] = 1 so that sigma_R sqrt(Y) has the same average
# level as the regime-switching sigma_R. Same process as pinn_pide_sv (kappa 1, mu 0.04, xi 0.2) in
# units of 0.04: mu_v = 0.04 / 0.04, xi = 0.2 / sqrt(0.04). With Y ≡ 1 the model is the RS model.
kappa_v = 1.0
mu_v = 1.0
xi = 1.0          # Feller: 2·kappa_v·mu_v = 2 ≥ xi² = 1

# Generator of the stage process R_t (rows sum to 0); Stage 3 is absorbing
Q = np.array([[-0.5,  0.3, 0.2],
              [ 0.3, -0.6, 0.3],
              [ 0.0,  0.0, 0.0]])
R_default = 2                        # entering Stage 3 = default, so Phi_3 ≡ 1
n_regimes = 2                        # live stages learned by the PINN (one head each)

mu_jump = -0.1
sigma_jump = 0.05
lam = 0.5          # Poisson jump intensity

x_barrier = 0.0    # default barrier
T = 1.0            # time horizon

# --- Domain ---
x_min, x_max = -1.5, 2.5
u_min, u_max = 0.0, T
y_min, y_max = 0.0, 5.0   # P(Y > 5) ≈ 5e-4 under the stationary law Gamma(2, 0.5)

# --- Training sizes ---
N_interior = 5000
N_bc_upper = 1000    # upper bound: x in [x_upper_lo, x_max], Phi = P(R_u = Stage 3) = [expm(Q u)]_{r,3}
x_upper_lo = 2.0     # barrier-only PD ≤ 9e-4 at u = T for y ≤ 1; up to 0.034 at x = 2, y = 5 (Stage 2)
N_bc_lower = 1000    # lower bound: x in [x_min, 0], Phi = 1
N_ic = 800           # initial condition: u = 0 (400 at x=0, 400 at x>0)
N_mc = 250             # MC supervision points (split evenly across the live stages)
n_sim_mc = 4000     # MC paths per supervision point (same total cost as 1000 x 1000, 4x less variance)
```

## 2. Training points (cell 4)

```python
RANDOM_DATA = True
data_seed = None if RANDOM_DATA else 42

# Every (x, u, y) point below is used for all live stages: each network head gets the
# residual / boundary / initial-condition loss at the same points.

# 1. Interior collocation points — PDE residual enforced here
#    x in (x_barrier, x_max], u in (0, T], y in [y_min, y_max)
lhs_samples = qmc.LatinHypercube(d=3, seed=data_seed).random(n=N_interior)
x_int = torch.tensor(x_barrier + lhs_samples[:, 0:1] * (x_max - x_barrier),
                      dtype=torch.float32, device=device)
u_int = torch.tensor(lhs_samples[:, 1:2] * (u_max - u_min) + u_min + 1e-6,
                      dtype=torch.float32, device=device)
y_int = torch.tensor(lhs_samples[:, 2:3] * (y_max - y_min) + y_min,
                      dtype=torch.float32, device=device)

# 2. Upper bound: x in [x_upper_lo, x_max], any u.
#    Far from the barrier the only way to default is entering Stage 3, so the PD is the
#    stage-process probability P(R_u = Stage 3 | R_0 = r) = [expm(Q u)]_{r,3} (one column per stage).
#    The variance only moves the asset, so this target does not depend on y.
x_bc_upper = torch.rand(N_bc_upper, 1, device=device) * (x_max - x_upper_lo) + x_upper_lo
u_bc_upper = torch.rand(N_bc_upper, 1, device=device) * (u_max - u_min) + u_min + 1e-6
y_bc_upper = torch.rand(N_bc_upper, 1, device=device) * (y_max - y_min) + y_min
pd_inf = np.stack([expm(Q * u)[:n_regimes, R_default]
                   for u in u_bc_upper.cpu().numpy().ravel()])        # (N_bc_upper, n_regimes)
phi_bc_upper = torch.tensor(pd_inf, dtype=torch.float32, device=device)

# 3. Lower bound: x in [x_min, 0], any u, Phi = 1
x_bc_lower = torch.rand(N_bc_lower, 1, device=device) * (x_barrier - x_min) + x_min
u_bc_lower = torch.rand(N_bc_lower, 1, device=device) * (u_max - u_min) + u_min + 1e-6
y_bc_lower = torch.rand(N_bc_lower, 1, device=device) * (y_max - y_min) + y_min
phi_bc_lower = torch.ones(N_bc_lower, 1, device=device)

# 4. Initial condition: u = 0
N_ic_at_barrier = N_ic // 2
N_ic_above = N_ic - N_ic_at_barrier

x_ic_barrier = torch.zeros(N_ic_at_barrier, 1, device=device)
u_ic_barrier = torch.zeros(N_ic_at_barrier, 1, device=device)
y_ic_barrier = torch.rand(N_ic_at_barrier, 1, device=device) * (y_max - y_min) + y_min
phi_ic_barrier = torch.ones(N_ic_at_barrier, 1, device=device)

x_ic_above = torch.rand(N_ic_above, 1, device=device) * (x_max - x_barrier) + x_barrier + 1e-6
u_ic_above = torch.zeros(N_ic_above, 1, device=device)
y_ic_above = torch.rand(N_ic_above, 1, device=device) * (y_max - y_min) + y_min
phi_ic_above = torch.zeros(N_ic_above, 1, device=device)

# Combine all boundary/IC sets
x_bc = torch.cat([x_bc_upper, x_bc_lower, x_ic_barrier, x_ic_above], dim=0)
u_bc = torch.cat([u_bc_upper, u_bc_lower, u_ic_barrier, u_ic_above], dim=0)
y_bc = torch.cat([y_bc_upper, y_bc_lower, y_ic_barrier, y_ic_above], dim=0)
# Targets per stage: the upper band differs by stage, the other sets are the same for both
phi_bc = torch.cat([phi_bc_upper,
                    phi_bc_lower.expand(-1, n_regimes),
                    phi_ic_barrier.expand(-1, n_regimes),
                    phi_ic_above.expand(-1, n_regimes)], dim=0)        # (N_bc, n_regimes)

# 5. MC supervision points — concentrated near barrier where Φ transitions.
#    Each point also has a starting stage R_0 (alternating, so the stages are balanced).
x_mc_focus = 2.0
mc_seed = None if RANDOM_DATA else 43
lhs_mc = qmc.LatinHypercube(d=3, seed=mc_seed).random(n=N_mc)
x_mc_np = x_barrier + lhs_mc[:, 0] * (x_mc_focus - x_barrier) + 1e-3
u_mc_np = lhs_mc[:, 1] * (u_max - u_min) + u_min + 1e-3
y_mc_np = lhs_mc[:, 2] * (y_max - y_min) + y_min
r_mc_np = np.arange(N_mc) % n_regimes
```

## 3. Monte Carlo supervision (cell 6)

```python
def gen_jump_mc_vectorized(k_r, theta_r, sigma_r, Q, R_default, kappa_v, mu_v, xi,
                           mu_jump, sigma_jump, lam, dt, x_0, r_0, y_0, n_sim, barrier, T):
    """Vectorized MC estimation of default probability for a single (x_0, R_0, Y_0, T) point.

    Simulates n_sim paths in parallel using NumPy. Paths are absorbed once they
    hit the barrier, and only alive paths receive new increments each step.
    Jump totals exploit the identity: sum of k iid N(mu, sigma^2) ~ N(k*mu, k*sigma^2).
    Each path carries its stage R_t and variance Y_t: the asset moves with that stage's (k, theta)
    and volatility sigma_R sqrt(Y), then the stage moves according to the one-step transition
    matrix P(dt) = expm(Q dt). The CIR variance uses full-truncation Euler (max(Y, 0)).
    Entering the absorbing default stage counts as default, as does hitting the barrier.
    The step count uses ceil so the horizon T is hit exactly, and the barrier is shifted by
    0.5826 * sigma_R * sqrt(Y) * sqrt(dt) (Broadie–Glasserman) to correct for discrete monitoring.
    """
    n_steps = max(int(np.ceil(T / dt)), 1)
    dt = T / n_steps
    P_cum = np.cumsum(expm(Q * dt), axis=1)          # row-wise CDF of P(dt)
    n_states = Q.shape[0]
    x = np.full(n_sim, x_0)
    r = np.full(n_sim, r_0)
    y = np.full(n_sim, y_0)
    defaulted = np.zeros(n_sim, dtype=bool)
    sqrt_dt = np.sqrt(dt)

    for _ in range(n_steps):
        alive = ~defaulted
        n_alive = alive.sum()
        if n_alive == 0:
            break

        dW = np.random.randn(n_alive) * sqrt_dt
        n_jumps = np.random.poisson(lam * dt, size=n_alive)
        jump_total = np.where(
            n_jumps > 0,
            n_jumps * mu_jump + np.sqrt(n_jumps) * sigma_jump * np.random.randn(n_alive),
            0.0,
        )

        r_alive = r[alive]
        y_pos = np.maximum(y[alive], 0.0)
        vol = sigma_r[r_alive] * np.sqrt(y_pos)
        dW_y = np.random.randn(n_alive) * sqrt_dt

        x[alive] += (k_r[r_alive] * (theta_r[r_alive] - x[alive]) * dt
                      + vol * dW
                      + jump_total)
        y[alive] += kappa_v * (mu_v - y_pos) * dt + xi * np.sqrt(y_pos) * dW_y
        hit = x[alive] <= barrier + 0.5826 * vol * sqrt_dt

        # Stage transition over the step: inverse-CDF draw from row R_t of P(dt)
        draw = np.random.rand(n_alive)
        r[alive] = np.minimum((draw[:, None] > P_cum[r_alive]).sum(axis=1), n_states - 1)

        defaulted[alive] = hit | (r[alive] == R_default)

    return defaulted.mean()

# Pre-compute MC ruin probabilities at supervision points
dt_mc = 0.01
phi_mc_list = []

for k in range(N_mc):
    rp = gen_jump_mc_vectorized(
        k_r=k_r, theta_r=theta_r, sigma_r=sigma_r, Q=Q, R_default=R_default,
        kappa_v=kappa_v, mu_v=mu_v, xi=xi,
        mu_jump=mu_jump, sigma_jump=sigma_jump, lam=lam,
        dt=dt_mc, x_0=x_mc_np[k], r_0=r_mc_np[k], y_0=y_mc_np[k], n_sim=n_sim_mc,
        barrier=float(x_barrier), T=u_mc_np[k],
    )
    phi_mc_list.append(rp)

x_mc = torch.tensor(x_mc_np.reshape(-1, 1), dtype=torch.float32, device=device)
u_mc = torch.tensor(u_mc_np.reshape(-1, 1), dtype=torch.float32, device=device)
y_mc = torch.tensor(y_mc_np.reshape(-1, 1), dtype=torch.float32, device=device)
r_mc = torch.tensor(r_mc_np.reshape(-1, 1), dtype=torch.long, device=device)
phi_mc = torch.tensor(np.array(phi_mc_list).reshape(-1, 1), dtype=torch.float32, device=device)

# Expected MC loss of the *true* PD against these noisy targets: Var(p_hat) = p(1-p)/n per point,
# averaged per stage and summed over stages (same reduction as loss_mc). The MC loss cannot go below this.
mc_noise_floor = sum(
    (phi_mc[r_mc == r] * (1 - phi_mc[r_mc == r])).mean().item() / n_sim_mc for r in range(n_regimes)
)
```

## 4. Model (cell 8)

```python
class PINN(nn.Module):
    def __init__(self, hidden_dim=64, n_hidden=4, n_regimes=2,
                 x_lo=-3.0, x_hi=4.0, u_lo=0.0, u_hi=1.0, y_lo=0.0, y_hi=5.0):
        super().__init__()
        self.register_buffer("x_mid", torch.tensor((x_lo + x_hi) / 2))
        self.register_buffer("x_half", torch.tensor((x_hi - x_lo) / 2))
        self.register_buffer("u_mid", torch.tensor((u_lo + u_hi) / 2))
        self.register_buffer("u_half", torch.tensor((u_hi - u_lo) / 2))
        self.register_buffer("y_mid", torch.tensor((y_lo + y_hi) / 2))
        self.register_buffer("y_half", torch.tensor((y_hi - y_lo) / 2))

        # Hidden layers shared by all stages
        layers = [nn.Linear(3, hidden_dim), nn.SiLU()]
        for _ in range(n_hidden - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.SiLU()]
        self.trunk = nn.Sequential(*layers)

        # One output head per live stage
        self.heads = nn.ModuleList(
            [nn.Sequential(nn.Linear(hidden_dim, 1), nn.Sigmoid()) for _ in range(n_regimes)]
        )

    def forward(self, xuy):
        x_norm = (xuy[:, 0:1] - self.x_mid) / self.x_half
        u_norm = (xuy[:, 1:2] - self.u_mid) / self.u_half
        y_norm = (xuy[:, 2:3] - self.y_mid) / self.y_half
        h = self.trunk(torch.cat([x_norm, u_norm, y_norm], dim=1))
        return torch.cat([head(h) for head in self.heads], dim=1)   # (N, n_regimes)

model = PINN(n_regimes=n_regimes, x_lo=x_min, x_hi=x_max, u_lo=u_min, u_hi=u_max,
             y_lo=y_min, y_hi=y_max).to(device)
```

## 5. Loss (cell 10)

```python
# Quadrature grid for the integral term
N_z = 200
z_lo = mu_jump - 5.0 * sigma_jump
z_hi = mu_jump + 5.0 * sigma_jump
z_quad = torch.linspace(z_lo, z_hi, N_z, device=device)

def gaussian_pdf(z, mu, sig):
    return (1.0 / (sig * (2.0 * torch.pi) ** 0.5)) * torch.exp(-0.5 * ((z - mu) / sig) ** 2)

nu_weights = lam * gaussian_pdf(z_quad, mu_jump, sigma_jump)  # (N_z,)

# Rows of Q for the live stages. Because each row of Q sums to 0,
#   sum_j q_rj Phi_j = sum_{j != r} q_rj (Phi_j - Phi_r),
# so the coupling term of eq. 3.40 is a matrix product with Phi_3 ≡ 1 appended.
Q_live = torch.tensor(Q[:n_regimes], dtype=torch.float32, device=device)   # (n_regimes, 3)


def compute_loss(model, x_int, u_int, y_int, x_bc, u_bc, y_bc, phi_bc,
                 x_mc, u_mc, y_mc, r_mc, phi_mc):

    # ── 1. Network output on interior points, all stages at once ──
    x = x_int.detach().requires_grad_(True)
    u = u_int.detach().requires_grad_(True)
    y = y_int.detach().requires_grad_(True)

    Phi = model(torch.cat([x, u, y], dim=1))  # (N, n_regimes)
    N = x.shape[0]

    # ── 2. Integral term via torch.trapz (jumps move x only; stage and variance are unchanged) ──
    x_shifted = x + z_quad.unsqueeze(0)            # (N, N_z)
    u_expand = u.expand(-1, N_z)                    # (N, N_z)
    y_expand = y.expand(-1, N_z)                    # (N, N_z)

    inp = torch.stack([x_shifted.reshape(-1),
                       u_expand.reshape(-1),
                       y_expand.reshape(-1)], dim=1)  # (N*N_z, 3)
    Phi_shifted = model(inp).reshape(N, N_z, n_regimes)   # (N, N_z, n_regimes)

    integrand = (Phi_shifted - Phi.unsqueeze(1)) * nu_weights.view(1, -1, 1)
    integral = torch.trapz(integrand, z_quad, dim=1)       # (N, n_regimes)

    # ── 3. Coupling term: sum_{j != r} q_rj (Phi_j - Phi_r), with Phi_default ≡ 1 ──
    Phi_all = torch.cat([Phi, torch.ones_like(Phi[:, :1])], dim=1)   # (N, 3)
    coupling = Phi_all @ Q_live.T                                    # (N, n_regimes)

    # ── 4. Per-stage PIDE residual (eq. 3.56) ──
    loss_interior_r = []
    for r in range(n_regimes):
        Phi_r = Phi[:, r:r + 1]
        ones = torch.ones_like(Phi_r)
        dPhi_dx = torch.autograd.grad(Phi_r, x, grad_outputs=ones, create_graph=True)[0]
        dPhi_du = torch.autograd.grad(Phi_r, u, grad_outputs=ones, create_graph=True)[0]
        dPhi_dy = torch.autograd.grad(Phi_r, y, grad_outputs=ones, create_graph=True)[0]
        d2Phi_dx2 = torch.autograd.grad(dPhi_dx, x, grad_outputs=torch.ones_like(dPhi_dx),
                                        create_graph=True)[0]
        d2Phi_dy2 = torch.autograd.grad(dPhi_dy, y, grad_outputs=torch.ones_like(dPhi_dy),
                                        create_graph=True)[0]

        drift_term = k_r[r] * (theta_r[r] - x) * dPhi_dx + kappa_v * (mu_v - y) * dPhi_dy
        diffusion_term = 0.5 * sigma_r[r] ** 2 * y * d2Phi_dx2 + 0.5 * xi ** 2 * y * d2Phi_dy2

        residual = (dPhi_du - drift_term - diffusion_term
                    - coupling[:, r:r + 1] - integral[:, r:r + 1])
        loss_interior_r.append(torch.mean(residual ** 2))
    loss_interior = sum(loss_interior_r)

    # ── 5. Boundary loss (per-stage targets: phi_bc is (N_bc, n_regimes)) ──
    Phi_bc_pred = model(torch.cat([x_bc, u_bc, y_bc], dim=1))       # (N_bc, n_regimes)
    loss_boundary = torch.mean((Phi_bc_pred - phi_bc) ** 2, dim=0).sum()

    # ── 6. MC-driven loss: each MC point supervises the head of its starting stage ──
    Phi_mc_pred = model(torch.cat([x_mc, u_mc, y_mc], dim=1)).gather(1, r_mc)   # (N_mc, 1)
    sq_err = (Phi_mc_pred - phi_mc) ** 2
    loss_mc = sum(sq_err[r_mc == r].mean() for r in range(n_regimes))

    loss = loss_interior + 0.1 * loss_boundary + loss_mc
    return (loss, loss_interior.item(), loss_boundary.item(), loss_mc.item(),
            [l.item() for l in loss_interior_r])
```

## 6. Training loop (cell 12), summarised

1. **Adam:** `torch.optim.Adam(lr=2e-3)` for 2000 epochs. Each epoch: `compute_loss` → `backward` →
   `clip_grad_norm_(1.0)` → `step`. The lowest-loss `state_dict` is kept. Note: the state is cloned *after* the
   step whose pre-step loss was lowest (off by one, inherited from the original notebook). The best state is
   loaded at the end.
2. **SSBroyden** (`scimba_torch.optimizers.ssbroyden.SSBroyden`, installed with `pip --no-deps`):
   - Importing scimba sets torch's default dtype/device to float64/cuda; the notebook resets them to float32/cpu.
   - The dense inverse Hessian `state["Hk"]` (12,866², 0.66 GB) is moved to the GPU in float32.
   - Each `step(closure)` evaluates the loss at the current parameters, runs a strong-Wolfe line search along
     $-H_k g_k$, then applies the self-scaled Broyden update of $H_k$ (Urbán, Stefanou & Pons 2025).
   - The loss of the first closure call (pre-step) is recorded and paired with the pre-step `state_dict` for
     best-state tracking.
   - If `step()` skips the update (NaN/Inf) 5 times in a row, `Hk` is reset to the identity.
   - The best state across Adam and SSBroyden is loaded at the end.
3. **Logged metrics:**
   - `total_loss`, `interior_loss`, `interior_loss_stage{1,2}`, `boundary_loss`, `mc_loss`
   - `best_adam_loss`, `best_ssb_loss`, `best_total_loss`
   - `ssb_function_evals`, `ssb_H_resets`, `train_time_s`, `mc_noise_floor`

## 7. Known limitations / open points

- **Upper-band target ignores barrier hits.** Error $\le 10^{-3}$ for $y \le 1$, up to 0.034 at $x = 2$, $y = 5$ (Stage 2).
  Moving $x_{\max}$ out would remove this.
- **No Neumann condition at $y_{\max}$**, unlike thesis 3.57.
- **Jump integral is not masked** for $x + z \le 0$. It relies on the network being softly pinned to 1 there by the
  lower band (loss weight 0.1).
- **Initial-condition corner $(0,0)$ is discontinuous** (target 1 at $x = 0$, 0 for $x > 0$).
- **MC noise floor** ($\sum_\rho \overline{p(1-p)}/n$) bounds `mc_loss` from below. The total loss is not an error metric.
- **No independent validation** (high-accuracy MC or finite differences). The thesis gives no finite-difference
  scheme for 3.56 (Remark 4.4.3).

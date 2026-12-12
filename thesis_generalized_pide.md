# Generalized PD PIDE: thesis extract

Source: K. Georgiou, *Discrete, continuous and machine learning models with applications in credit risk*,
PhD thesis, AUEB (2023), supervisor A.N. Yannacopoulos. Equation numbers are the thesis's.
Sections 1–5 are transcribed from the thesis (page numbers = thesis numbering). Section 6 is **not** from
the thesis: it lists how `pinn_pide_generalized.ipynb` maps to and deviates from it.

---

## 1. Background: continuous-time Markov chain (§1.2.1.2, p. 3)

Stage process $R_t$ on a finite state space $\mathcal{R}$:

$$
\mathbb{P}(R_{t+\delta} = j \mid R_t = i) =
\begin{cases} q_{ij}\delta + o(\delta), & i \ne j \\ 1 + q_{ii}\delta + o(\delta) \end{cases}
\qquad (1.2)
$$

with $\sum_j q_{ij} = 0$ and $q_{ij} \ge 0$ for $i \ne j$. $Q = (q_{ij})$ is the generator. The transition matrix
$P(t)$, $p_{ij}(t) = \mathbb{P}(R_t = j \mid R_0 = i)$, satisfies $P'(t) = P(t)Q$, hence

$$
P(t) = e^{tQ}. \qquad (1.4)
$$

## 2. Models (§3.3, pp. 44–46)

**Regime switching (3.3):**
$$
dG_u = k(R_u)\big(\theta(R_u) - G_u\big)du + \sigma(R_u)\,dB_u + \int_{\mathbb{R}} z\,N(du,dz),\quad G_0 = x,\ R_0 = \rho.
$$
The thesis writes $k_\rho, \theta_\rho, \sigma_\rho$ for short.

**Stochastic volatility (3.5)** ($B_t$ and $W_t$ independent Brownian motions, CIR variance):
$$
dG_u = k(\theta - G_u)du + \sqrt{Y_u}\,dB_u + \int_{\mathbb{R}} z\,N(dt,dz),\quad G_0 = x;\qquad
dY_u = \kappa(\mu - Y_u)du + \xi\sqrt{Y_u}\,dW_u,\quad Y_0 = y.
$$

**Generalized model, Definition 3.3.1 (3.7):** the triple $(G_t, R_t, Y_t)$ with
$$
\begin{cases}
dG_u = k(R_u)\big(\theta(R_u) - G_u\big)du + \sigma(R_u)\sqrt{Y_u}\,dB_u + \int_{\mathbb{R}} z\,N(du,dz), & G_0 = x,\\[2pt]
dY_u = \kappa(\mu - Y_u)du + \xi\sqrt{Y_u}\,dW_u, &
\end{cases}
$$
$R_0 = \rho$, $Y_0 = y$.

## 3. PD and survival functions (§3.3.3, pp. 46–47)

By time-homogeneity (Lemma 3.3.4), PD with variable start and maturity depends only on $u = t - s$:
$$
\Psi(x,\rho,y,u) := \mathbb{P}\Big(\inf_{r \le u} G_r \le 0 \,\Big|\, G_0 = x, R_0 = \rho, Y_0 = y\Big), \qquad (3.10)
$$
$$
\Phi(x,\rho,y,u) := 1 - \Psi(x,\rho,y,u) = \mathbb{P}\Big(\inf_{r \le u} G^{(x,\rho,y)}_r > 0\Big). \qquad (3.11)
$$
**In the thesis, $\Phi$ is the survival probability.** The barrier is at 0.

## 4. PIDEs (§3.5, pp. 55–64)

The survival function is a **viscosity** solution (Prop. 3.5.2, eq. 3.34) of the operator below. It is derived
as a **classical** solution from the integral equations in Lemma 3.5.5 and Theorem 3.5.6.

### 4.1 Generalized model: Theorem 3.5.6 (p. 62)

Under model (3.7), for $(x,\rho,y,u) \in \mathcal{D} \times \mathcal{R} \times \mathcal{V} \times [0,T]$:

$$
\begin{aligned}
\frac{\partial \Phi}{\partial u}(x,\rho,y,u) ={}& k_\rho(\theta_\rho - x)\frac{\partial \Phi}{\partial x}
+ \kappa(\mu - y)\frac{\partial \Phi}{\partial y}
+ \tfrac12 y\,\sigma_\rho^2 \frac{\partial^2 \Phi}{\partial x^2}
+ \tfrac12 \xi^2 y \frac{\partial^2 \Phi}{\partial y^2} \\
&+ \sum_{j \ne \rho} q_{\rho j}\big(\Phi(x,j,y,u) - \Phi(x,\rho,y,u)\big)
+ \int_{\mathbb{R}} \big(\Phi(x+z,\rho,y,u) - \Phi(x,\rho,y,u)\big)\,\nu(dz)
\end{aligned}
\qquad (3.56)
$$

Initial and boundary conditions:
$$
\begin{aligned}
&\Phi(x,\rho,y,0) = \mathbb{1}_{\{x>0\}}, && (x,\rho,y) \in \mathcal{D}\times\mathcal{R}\times\mathcal{V},\\
&\Phi(0,\rho,y,u) = 0, && (\rho,y,u) \in \mathcal{R}\times\mathcal{V}\times[0,T],\\
&\Phi(x,\rho,y,u) \to 1 \text{ as } x \to \infty, && (\rho,y,u) \in \mathcal{R}\times\mathcal{V}\times[0,T],\\
&\tfrac{\partial \Phi}{\partial y}(x,\rho,y,u) = 0 \text{ as } y \to \infty, && (x,\rho,u) \in \mathcal{D}\times\mathcal{R}\times[0,T].
\end{aligned}
\qquad (3.57)
$$

Generator used in the proof (3.60):
$$
\mathcal{L}_3 f = k_\rho(\theta_\rho - x) f_x + \kappa(\mu - y) f_y + \tfrac12 \sigma_\rho^2 y f_{xx} + \tfrac12 \xi^2 y f_{yy}
+ \sum_{j\ne\rho} q_{\rho j}\big(f(x,j,y,t) - f(x,\rho,y,t)\big).
$$
The proof concludes $\mathcal{L}_3\Phi = \partial_u\Phi - \lambda\big(\int_{\mathbb{R}}\Phi(x+z,\rho,y,u)\,dF(z) - \Phi\big)$.
So the jump term is compound Poisson, $\nu(dz) = \lambda\,dF(z)$, with no compensator term (see also 3.48–3.49).

### 4.2 Special cases

**Regime switching, Lemma 3.5.5(i) (3.40):**
$$
\frac{\partial \Phi}{\partial u}(x,\rho,u) = k_\rho(\theta_\rho - x)\Phi_x + \tfrac12\sigma_\rho^2\Phi_{xx}
+ \sum_{j\ne\rho} q_{\rho j}\big(\Phi(x,j,u) - \Phi(x,\rho,u)\big)
+ \int_{\mathbb{R}}\big(\Phi(x+z,\rho,u) - \Phi(x,\rho,u)\big)\nu(dz),
$$
with $\Phi(x,\rho,0) = \mathbb{1}_{\{x>0\}}$, $\Phi(0,\rho,u) = 0$, $\Phi \to 1$ as $x\to\infty$.

**Stochastic volatility, Lemma 3.5.5(ii) (3.41–3.42):**
$$
\frac{\partial \Phi}{\partial u}(x,y,u) = k(\theta - x)\Phi_x + \kappa(\mu - y)\Phi_y + \tfrac12 y\Phi_{xx} + \tfrac12\xi^2 y\Phi_{yy}
+ \int_{\mathbb{R}}\big(\Phi(x+z,y,u) - \Phi(x,y,u)\big)\nu(dz),
$$
with the same conditions as 3.57 minus the regime index.

**One-dimensional, Corollary 3.5.7 (3.63–3.64):**
$\partial_u\Phi = k(\theta - x)\Phi_x + \tfrac12\sigma^2\Phi_{xx} + \int(\Phi(x+z,u) - \Phi(x,u))\nu(dz)$, with
$\Phi(x,0) = \mathbb{1}_{\{x>0\}}$, $\Phi(0,u) = 0$, $\Phi \to 1$ as $x \to \infty$.

### 4.3 Regularity (§3.5.3, pp. 64–67)

Prop. 3.5.10 gives a solution of the 1D PIDE in $C^{2+\alpha,\frac{2+\alpha}{2}}(\bar Q_T)$. The proof uses a fixed
point on a short horizon $\delta$, then steps forward. Remark 3.5.11 says this extends to $x \in \mathbb{R}^d$ (stochastic
volatility) and is "expected" to hold for regime switching (coupled parabolic PIDEs). It is not proven there.

## 5. Numerical context and the parameter example (Ch. 4)

- **Remark 4.4.3 (p. 77):** finite-difference schemes are given for the 1D, regime-switching (4.17–4.20) and
  stochastic-volatility (4.22–4.27, ADI upwinding, $y \in [0, Y_{\max}]$) models. For the generalized model
  (3.56), "the combination of the regime switching and stochastic volatility variables lead to an intractable
  numerical scheme, plagued with the 'curse of dimensionality'". **No reference solver is given for 3.56.**
- **Lemma 4.3.1:** the regime-switching implicit scheme is stable and monotone if $\Delta x \le \sigma_r^2/(k_r\theta_r)$
  and $\Delta t \le 1/(\lambda \hat I)$.
- **Example 4.5.3 (pp. 82–83), the regime parameters used in the notebook.** IFRS 9 stages, with Stage 3 = default:
  $$
  dG_t = k_i(\theta_i - G_t)dt + \sigma_i dB_t + \int z\,N(dt,dz)\quad \text{if } R_t = \text{Stage } i,
  $$
  $(k_1,k_2,k_3) = (0.3, 0.2, 0.0)$, $(\theta_1,\theta_2,\theta_3) = (0.8, 0.5, 0.0)$, $(\sigma_1,\sigma_2,\sigma_3) = (0.3, 0.5, 0.0)$,
  $$
  Q = \begin{pmatrix} -0.5 & 0.3 & 0.2 \\ 0.3 & -0.6 & 0.3 \\ 0 & 0 & 0 \end{pmatrix},\qquad
  P = e^{Q} = \begin{pmatrix} 0.63 & 0.18 & 0.19 \\ 0.18 & 0.57 & 0.25 \\ 0 & 0 & 1 \end{pmatrix}. \quad (4.37)
  $$
  The thesis example also uses $Z \sim N(0, 0.5)$, $\lambda = 1$, $\mathcal{D} = [-6, 6]$ and $T = 10$. **The notebook does
  not use these** (see §6). Fig. 4.2 caption: for $R_0 = $ Stage 3, "we have $\Phi(x,u) \equiv 0$" (survival), i.e.
  Stage 3 is absorbing default. Eq. 4.34 likewise books a transition to Stage 3 with "PD = 100%".

### Known typos in the thesis proofs (the theorem statements are consistent)
- (3.45) and (3.55) mix $Q$ and $f$ inside the generator definitions.
- (3.52) and (3.58) write $\partial p/\partial t$ for $\partial p/\partial u$. (3.58) has $k_\rho(\theta - x)$ instead of $\theta_\rho$.
- (3.60) mixes the argument $t$ and $u$.

---

## 6. Notebook `pinn_pide_generalized.ipynb`: mapping and deviations (NOT from the thesis)

**Unknown and solver.**
- Solves for the **PD** $\Psi = 1 - \Phi$. It satisfies the same PIDE (constants are annihilated by every
  term), with the boundary values flipped.
- A PINN with shared hidden layers (4×64, SiLU) on inputs $(x, u, y)$ and one sigmoid head per live stage
  (Stage 1, Stage 2).
- Stage 3 is not learned: $\Psi_3 \equiv 1$ is hard-coded, so the coupling term includes $q_{\rho 3}(1 - \Psi_\rho)$.

**Parameters.**
- Stage parameters from Example 4.5.3.
- Jumps $Z \sim N(-0.1, 0.05^2)$, $\lambda = 0.5$, $T = 1$, $x \in [-1.5, 2.5]$: **not** the example's values.
- Variance: CIR with $\kappa = 1$, $\mu = 1$, $\xi = 1$, $y \in [0, 5]$. It is normalised to $E[Y] = 1$, so $\sigma_\rho\sqrt{Y}$ has
  the regime-switching volatility level on average. The Feller condition $2\kappa\mu \ge \xi^2$ holds.

**Conditions imposed.**
- $\Psi = 1$ for $x \in [-1.5, 0]$ (soft, sampled band).
- $\Psi(x, \cdot, \cdot, 0) = 0$ for $x > 0$, plus 400 points at $(x, u) = (0, 0)$ with target 1.
- **Upper band deviates from 3.57.** The notebook does not use "$\Phi \to 1$ as $x \to \infty$" (PD $\to 0$). On
  $x \in [2, 2.5]$ it uses PD $= [e^{Qu}]_{\rho,3}$, because with an absorbing default stage the large-$x$ limit of 3.56
  is $dΨ/du = Q\Psi$ with $\Psi_3 = 1$, not 0. This target ignores barrier hits. MC shows those are $\le 10^{-3}$ for
  $y \le 1$, but up to 0.034 at $x = 2$, $y = 5$ (Stage 2).
- **No Neumann condition at $y_{\max}$** (3.57's $\partial_y\Phi = 0$ is omitted). **None at $y = 0$** (the equation
  degenerates there; by Feller/Fichera, $2\kappa\mu \ge \xi^2$, no condition is needed).

**Loss.**
- Per-stage residual of 3.56 (in PD form) at 5000 interior points.
- Jump integral by a 200-node trapezoid rule over $\mu_J \pm 5\sigma_J$. No masking for $x + z \le 0$: the network
  is queried there and only softly pinned to 1 by the lower band.
- Total = $\sum_\rho$ interior $+ 0.1\sum_\rho$ boundary $+ \sum_\rho$ MC.

**MC supervision.**
- 250 points $(x_0 \in (0, 2], u, y_0, R_0)$ × 4000 paths, $dt = 0.01$ (ceil steps).
- Euler asset step with volatility $\sigma_R\sqrt{Y^+}$; full-truncation CIR.
- Stage step from $e^{Q\,dt}$; default = barrier hit (Broadie–Glasserman shift $0.5826\,\sigma_R\sqrt{Y^+ dt}$) or
  entry to Stage 3.

**Training.** Adam (2000 epochs, lr 2e-3, gradient clipping 1.0), then SSBroyden (scimba, 2000 iterations,
strong Wolfe line search).

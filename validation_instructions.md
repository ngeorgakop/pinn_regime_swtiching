# Validating the PINN PD surface (`pinn_pide_generalized.ipynb`)

Purpose: decide whether the learned PD surface is correct, in particular whether the steep wall at the
barrier has the right width, and whether the large-x floor and the y-dependence are right. The 3D surface
plot cannot answer this. The check compares the network against an independent Monte Carlo reference on a
fixed grid and returns PASS / MARGINAL / FAIL with a diagnosis.

Files in this folder:

| File | What it is |
|---|---|
| `mc_reference.py` | Generates the reference. 100k paths per point, dt = 0.005, same scheme as the notebook's MC but 25x more paths and half the step. Re-run only if the model parameters in cell 2 change. |
| `mc_reference.csv` | 240 reference points: stage in {1, 2}, u in {0.1, 0.25, 0.5, 1}, y in {0.5, 1, 3}, x in {0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 2.5}. Columns `pd_mc`, `se_mc` (standard error, at most 0.0016), `floor` = `[expm(Qu)]_(stage,3)`. |
| `validate_pinn.py` | Scores a predictor against the CSV and prints the verdict. Run it directly to execute its self-test. |

## 1. What the solution must look like

For reference, PD at y = 1 (full model: switching, CIR variance, jumps):

| u | Stage | x=0.05 | 0.1 | 0.2 | 0.3 | 0.5 | 0.75 | 1.0 | 1.5 | 2.0 | 2.5 | floor |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.25 | 1 | 0.684 | 0.453 | 0.192 | 0.094 | 0.052 | 0.050 | 0.049 | 0.050 | 0.050 | 0.049 | 0.050 |
| 0.25 | 2 | 0.840 | 0.694 | 0.448 | 0.278 | 0.118 | 0.076 | 0.071 | 0.071 | 0.070 | 0.070 | 0.071 |
| 1.0 | 1 | 0.830 | 0.700 | 0.513 | 0.393 | 0.272 | 0.215 | 0.199 | 0.193 | 0.190 | 0.191 | 0.191 |
| 1.0 | 2 | 0.930 | 0.863 | 0.737 | 0.628 | 0.467 | 0.351 | 0.293 | 0.258 | 0.251 | 0.248 | 0.250 |

Structural facts the check tests:

1. **Width of the wall.** The transition from 1 to the floor has width of order sigma_rho * sqrt(y u). At
   u = 0.25 the Stage 1 curve is half-way down at x ≈ 0.09; at u = 1 at x ≈ 0.2. Stage 2 is roughly twice as
   wide. A wall that looks vertical in a 3D plot spanning x in [-1.5, 2.5] is therefore expected. What is not
   acceptable is a wall narrower than this.
2. **Floor.** For x ≥ 2 the PD equals the CTMC default probability `[expm(Qu)]_(rho,3)`: 0.191 (Stage 1) and
   0.250 (Stage 2) at u = 1. It is not zero.
3. **Lower bound.** PD ≥ `[expm(Qu)]_(rho,3)` everywhere, because entering Stage 3 is a sure default.
4. **Monotonicity.** PD is non-increasing in x and non-decreasing in u.
5. **y-dependence.** Higher y widens the wall. At u = 1, x = 0.5, Stage 1: 0.237 (y = 0.5), 0.272 (y = 1),
   0.399 (y = 3).

## 2. How to run the check

Add one cell at the end of the notebook, after training (or after `model.load_state_dict(torch.load("model_gen.pt"))`).
`mc_reference.csv` and `validate_pinn.py` must be in the working directory (on Databricks, upload them next to
the notebook or point `csv_path` at a workspace path and `sys.path.append` the folder).

```python
import sys; sys.path.append(".")
from validate_pinn import validate

def predict(xuy):                                   # xuy: (N, 3) numpy array of (x, u, y)
    with torch.no_grad():
        return model(torch.tensor(xuy, dtype=torch.float32, device=device)).cpu().numpy()  # (N, 2)

report = validate(predict, "mc_reference.csv")      # prints verdict, metrics, diagnosis, per-slice table
mlflow.log_metrics({"val_max_err": report["metrics"]["max_err"],
                    "val_rmse": report["metrics"]["rmse"],
                    "val_floor_err": report["metrics"]["floor_err"],
                    "val_hw_ratio_min": report["metrics"]["hw_ratio_min"],
                    "val_hw_ratio_max": report["metrics"]["hw_ratio_max"]})
mlflow.log_param("val_verdict", report["verdict"])
```

Optional 2D slice plot, which is the picture that should replace the 3D surface:

```python
import matplotlib.pyplot as plt
pts = report["points"]
fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharey=True)
for i, s in enumerate((1, 2)):
    for j, y in enumerate((0.5, 1.0, 3.0)):
        ax = axes[i, j]
        for u in (0.1, 0.25, 0.5, 1.0):
            g = pts[(pts.stage == s) & (pts.y == y) & (pts.u == u)].sort_values("x")
            xf = np.linspace(0, 2.5, 300)
            pf = predict(np.column_stack([xf, np.full_like(xf, u), np.full_like(xf, y)]))[:, s - 1]
            line, = ax.plot(xf, pf, label=f"u={u}")
            ax.plot(g.x, g.pd_mc, "o", color=line.get_color(), ms=4)
            ax.axhline(g.floor.iloc[0], color=line.get_color(), ls=":", lw=0.7)
        ax.set_title(f"Stage {s}, y={y}  (line = PINN, dots = MC, dotted = CTMC floor)")
        ax.set_xlabel("x"); ax.set_xlim(0, 2.5); ax.set_ylim(0, 1)
axes[0, 0].legend(); plt.tight_layout(); plt.show()
```

## 3. What the output contains

- `VERDICT: PASS | MARGINAL | FAIL`
- `max |err|`: largest |PINN - MC| over the 240 points.
- `RMSE`: root mean square of the same errors.
- `floor err`: largest |mean PINN on x ≥ 2 - CTMC floor| over the 24 (stage, u, y) slices.
- `half-width ratio [min, max]`: for each slice, the x where the PINN crosses (1 + floor)/2 divided by the x
  where the MC crosses it. 1.0 means the wall has the right width. Below 1 means too sharp. Only slices where
  the MC half-width is at least 0.1 are used, because the reference grid cannot resolve narrower walls.
- `below floor`: largest amount by which the PINN goes under the CTMC lower bound on a fine x grid.
- `mono x/u`: largest increase in x / largest decrease in u between neighbouring points.
- `max |err| by y`, `by u`: where the error lives.
- Diagnosis lines (see section 5), the per-slice table and the ten worst points.

## 4. Verdict rules

Tolerances are set from the reference's own accuracy. The MC standard error is at most 0.0016 and the
remaining discretisation bias after the Broadie-Glasserman correction is below 0.005, so a 0.02 pointwise
tolerance is at least four times the reference noise. A PINN whose total loss reaches 1e-4 (RMS residual 0.01)
should meet PASS.

| Metric | PASS | MARGINAL | FAIL |
|---|---|---|---|
| max abs error | ≤ 0.02 | ≤ 0.05 | > 0.05 |
| RMSE | ≤ 0.01 | ≤ 0.025 | > 0.025 |
| floor error | ≤ 0.01 | ≤ 0.03 | > 0.03 |
| half-width ratio | in [0.80, 1.25] | in [0.60, 1.60] | outside |
| below lower bound | ≤ 0.01 | ≤ 0.03 | > 0.03 |
| monotonicity violation | ≤ 0.005 | ≤ 0.02 | > 0.02 |

All metrics must meet a level for that level to be awarded.

- **PASS**: the surface is correct to within the reference accuracy, including the wall width. The sharpness
  seen in the 3D plot is the true solution. Report `max |err|` and `RMSE` as the accuracy of the solver.
- **MARGINAL**: the shape is right but the accuracy is not at the level a PINN should reach. Usually a
  training issue (loss not converged, loss weights) rather than a formulation issue. Read the diagnosis and
  the per-slice table to see whether the error is concentrated in one region, then apply the matching fix
  from section 5. Do not report the solver as validated.
- **FAIL**: the surface is wrong somewhere. The diagnosis says where. Fix and re-run; do not tune by eye.

## 5. Reading the diagnosis

| Diagnosis line | What it means | Most likely cause in this notebook | Fix |
|---|---|---|---|
| **TOO SHARP** | PINN reaches the floor closer to the barrier than MC. The visual concern is real. | Diffusion term under-weighted relative to the boundary/IC terms: the sigmoid head saturates at the (0, 0) corner and the lower band pins 1 below the barrier, so the cheapest way to lower the residual is a thin wall. Also caused by the jump integral reading an under-trained region below the barrier. | Mask the jump integral analytically for x + z ≤ 0 (add lambda F(-x), integrate the network only on z > -x). Increase MC supervision points in x in (0, 0.5]. Check that `interior_loss` is not dominated by the u → 0 layer; if it is, weight residuals by u or exclude u < 0.02. |
| **TOO FLAT** | Wall wider than MC. | Network too smooth near the barrier; boundary condition Psi(0, u) = 1 not reached (check `pd_pinn` at x = 0.05). | Raise the boundary weight from 0.1, or impose Psi = 1 for x ≤ 0 as a hard constraint in the architecture. |
| **FLOOR OFF** (negative) | PD at x ≥ 2 is below the CTMC value. | Upper band losing to the residual or to sigmoid saturation toward 0 from the IC. | Raise the upper-band weight; verify `phi_bc_upper` targets; extend the band in u. |
| **FLOOR OFF** (positive, worst at y = 3) | PD at x ≥ 2 above the CTMC value at high y. | This is the known band bias: at high y the barrier is still reachable from x = 2 and the band target ignores it. | Move `x_max` to 3.5 or 4 and shrink `x_min` to -0.4; the band target then holds to 1e-3. |
| **BELOW LOWER BOUND** | PD under `[expm(Qu)]_(rho,3)` somewhere. | Same as negative floor error, or the coupling term sign. | Check `coupling = Phi_all @ Q_live.T` and that the appended column is ones. Then as for floor. |
| **NON-MONOTONE IN x / u** | Oscillation or bump. | Residual not converged; typical after a divergent SSBroyden stretch. | Inspect the training history; use the best-state model; add the end-of-loop reload fix. |
| **y-DEPENDENCE WEAK** | Error at y = 3 more than twice the error at y = 1. | Network treats y as noise; the only y-dependent training signal is the residual plus 250 MC points. | Add the Neumann condition at y_max; add MC supervision points stratified in y; check `d2Phi_dy2` is not vanishing. |
| **SHORT-HORIZON ERROR** | Error at u = 0.1 more than twice the error at u = 1. | The IC discontinuity dominates; the network smears the step. | Weight the IC loss higher or sample u in the interior with density increasing toward 0; consider exact-time-zero ansatz. |

Several lines can appear together. Fix the first one listed, re-train, re-run.

## 6. Reporting the result

In the write-up state: the verdict, `max |err|`, `RMSE`, the half-width ratio range, the reference size
(240 points, 100k paths, dt = 0.005) and attach the 2D slice figure. A PASS here is an independent validation
of the solver against a reference that the thesis does not provide for equation 3.56 (Remark 4.4.3).

## 7. Limits of the check

- The reference is itself an Euler scheme. Its step-size bias was checked at the hardest points (x = 0.05 and
  0.1, u = 0.1, Stage 1) by re-running with dt = 0.002, 0.001 and 0.0005 at 400k paths: the values move by
  less than 0.003. Errors larger than that at short u are therefore the PINN's, not the reference's.
- The grid stops at y = 3. The notebook trains up to y = 5. Add y = 5 to `GRID` in `mc_reference.py` if
  high-variance behaviour matters for your use.
- The check covers y ∈ {0.5, 1, 3} and cannot detect errors confined to y < 0.5, where the equation is
  nearly degenerate.
- It validates values, not derivatives. A PASS does not certify the PDE residual itself.

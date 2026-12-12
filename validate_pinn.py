"""Validation of the PINN PD surface from pinn_pide_generalized.ipynb against mc_reference.csv.

Usage inside the notebook (after the model is trained or loaded):

    from validate_pinn import validate
    def predict(xuy):                      # xuy: (N, 3) numpy array of (x, u, y)
        with torch.no_grad():
            return model(torch.tensor(xuy, dtype=torch.float32, device=device)).cpu().numpy()
    report = validate(predict, "mc_reference.csv")

`predict` must return an (N, 2) array: column 0 = PD for R0 = Stage 1, column 1 = Stage 2.
See validation_instructions.md for how to read the verdict.
"""
import numpy as np
import pandas as pd

# Tolerances (see validation_instructions.md, section 4)
PASS = dict(max_err=0.02, rmse=0.01, floor_err=0.01, hw_ratio=(0.80, 1.25), below_floor=0.01, mono=0.005)
MARGINAL = dict(max_err=0.05, rmse=0.025, floor_err=0.03, hw_ratio=(0.60, 1.60), below_floor=0.03, mono=0.02)
HW_MIN_RESOLVED = 0.10   # half-width ratio only checked where the MC half-width is resolved by the grid


def _half_width(x, p, floor):
    """x where the curve (x, p) crosses (1 + floor)/2, by linear interpolation. (0, 1) is prepended."""
    mid = 0.5 * (1.0 + floor)
    xx = np.concatenate([[0.0], np.asarray(x)]); pp = np.concatenate([[1.0], np.asarray(p)])
    below = np.where(pp <= mid)[0]
    if len(below) == 0:
        return np.inf
    i = below[0]
    if i == 0:
        return 0.0
    x0, x1, p0, p1 = xx[i - 1], xx[i], pp[i - 1], pp[i]
    return x0 + (p0 - mid) / (p0 - p1) * (x1 - x0) if p0 != p1 else x1


def validate(predict, csv_path="mc_reference.csv", x_fine=None, verbose=True):
    ref = pd.read_csv(csv_path)
    if x_fine is None:
        x_fine = np.linspace(0.0, ref.x.max(), 501)[1:]

    # 1. pointwise errors at the reference points
    pts = ref[["x", "u", "y"]].to_numpy(dtype=np.float64)
    pred_all = np.asarray(predict(pts))
    ref = ref.copy()
    ref["pd_pinn"] = pred_all[np.arange(len(ref)), ref.stage.to_numpy() - 1]
    ref["err"] = ref.pd_pinn - ref.pd_mc

    # 2. per-slice diagnostics: half-width ratio, floor error, lower bound, monotonicity in x
    slices = []
    for (s, u, y), g in ref.groupby(["stage", "u", "y"]):
        g = g.sort_values("x")
        floor = g.floor.iloc[0]
        hw_mc = _half_width(g.x, g.pd_mc, floor)
        fine = np.column_stack([x_fine, np.full_like(x_fine, u), np.full_like(x_fine, y)])
        p_fine = np.asarray(predict(fine))[:, s - 1]
        hw_pinn = _half_width(x_fine, p_fine, floor)
        slices.append(dict(
            stage=s, u=u, y=y, floor=floor,
            hw_mc=hw_mc, hw_pinn=hw_pinn,
            hw_ratio=(hw_pinn / hw_mc) if hw_mc >= HW_MIN_RESOLVED else np.nan,
            floor_err=float(g[g.x >= 2.0].pd_pinn.mean() - floor),
            below_floor=float((p_fine - floor).min()),
            mono_viol=float(np.maximum(np.diff(p_fine), 0).max()),   # largest increase in x
            max_err=float(g.err.abs().max()),
        ))
    sl = pd.DataFrame(slices)

    # 3. monotonicity in u (PD must not decrease with horizon) at the reference x, y
    u_grid = np.sort(ref.u.unique())
    mono_u = 0.0
    for (s, y, x), _ in ref.groupby(["stage", "y", "x"]):
        pu = np.asarray(predict(np.column_stack([np.full_like(u_grid, x), u_grid, np.full_like(u_grid, y)])))[:, s - 1]
        mono_u = max(mono_u, float(np.maximum(-np.diff(pu), 0).max()))

    m = dict(
        max_err=float(ref.err.abs().max()),
        rmse=float(np.sqrt((ref.err ** 2).mean())),
        floor_err=float(sl.floor_err.abs().max()),
        hw_ratio_min=float(sl.hw_ratio.min(skipna=True)),
        hw_ratio_max=float(sl.hw_ratio.max(skipna=True)),
        below_floor=float(-min(sl.below_floor.min(), 0.0)),
        mono_x=float(sl.mono_viol.max()),
        mono_u=mono_u,
        max_err_by_y={float(y): float(g.err.abs().max()) for y, g in ref.groupby("y")},
        max_err_by_u={float(u): float(g.err.abs().max()) for u, g in ref.groupby("u")},
    )

    def ok(t):
        return (m["max_err"] <= t["max_err"] and m["rmse"] <= t["rmse"] and m["floor_err"] <= t["floor_err"]
                and t["hw_ratio"][0] <= m["hw_ratio_min"] and m["hw_ratio_max"] <= t["hw_ratio"][1]
                and m["below_floor"] <= t["below_floor"] and max(m["mono_x"], m["mono_u"]) <= t["mono"])

    verdict = "PASS" if ok(PASS) else ("MARGINAL" if ok(MARGINAL) else "FAIL")

    # 4. diagnosis: which failure pattern is present
    diag = []
    near = ref[(ref.x >= 0.1) & (ref.x <= 0.5)]
    if m["hw_ratio_min"] < PASS["hw_ratio"][0] or near.err.mean() < -PASS["max_err"]:
        diag.append("TOO SHARP: PINN drops to the floor closer to the barrier than MC (half-width ratio "
                    f"{m['hw_ratio_min']:.2f}, mean error on x in [0.1, 0.5] = {near.err.mean():+.3f}).")
    if m["hw_ratio_max"] > PASS["hw_ratio"][1] or near.err.mean() > PASS["max_err"]:
        diag.append("TOO FLAT: PINN transition wider than MC (half-width ratio "
                    f"{m['hw_ratio_max']:.2f}, mean error on x in [0.1, 0.5] = {near.err.mean():+.3f}).")
    if m["floor_err"] > PASS["floor_err"]:
        worst = sl.loc[sl.floor_err.abs().idxmax()]
        diag.append(f"FLOOR OFF: at x >= 2 the PINN is {worst.floor_err:+.3f} from the CTMC value "
                    f"(stage {int(worst.stage)}, u={worst.u}, y={worst.y}).")
    if m["below_floor"] > PASS["below_floor"]:
        diag.append(f"BELOW LOWER BOUND: PINN falls {m['below_floor']:.3f} under [expm(Qu)]_(rho,3) somewhere.")
    if m["mono_x"] > PASS["mono"]:
        diag.append(f"NON-MONOTONE IN x: PD increases by up to {m['mono_x']:.3f} between neighbouring x.")
    if m["mono_u"] > PASS["mono"]:
        diag.append(f"NON-MONOTONE IN u: PD decreases by up to {m['mono_u']:.3f} with longer horizon.")
    e_y = m["max_err_by_y"]
    if max(e_y.values()) > PASS["max_err"] and e_y[max(e_y)] > 2 * e_y[min(e_y, key=lambda k: abs(k - 1.0))]:
        diag.append("y-DEPENDENCE WEAK: error at the highest y is more than twice the error at y = 1.")
    e_u = m["max_err_by_u"]
    if max(e_u.values()) > PASS["max_err"] and e_u[min(e_u)] > 2 * e_u[max(e_u)]:
        diag.append("SHORT-HORIZON ERROR: error at the smallest u is more than twice the error at u = T.")

    if verbose:
        print(f"VERDICT: {verdict}")
        print(f"  max |err| {m['max_err']:.4f}   RMSE {m['rmse']:.4f}   floor err {m['floor_err']:.4f}   "
              f"half-width ratio [{m['hw_ratio_min']:.2f}, {m['hw_ratio_max']:.2f}]   "
              f"below floor {m['below_floor']:.4f}   mono x/u {m['mono_x']:.4f}/{m['mono_u']:.4f}")
        print("  max |err| by y:", {k: round(v, 4) for k, v in e_y.items()})
        print("  max |err| by u:", {k: round(v, 4) for k, v in e_u.items()})
        for d in diag:
            print("  -", d)
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            print("\nPer-slice summary:")
            print(sl.round(3).to_string(index=False))
            print("\nWorst 10 points:")
            print(ref.reindex(ref.err.abs().sort_values(ascending=False).index).head(10)
                  [["stage", "u", "y", "x", "pd_mc", "pd_pinn", "err"]].round(4).to_string(index=False))
    return dict(verdict=verdict, metrics=m, diagnosis=diag, points=ref, slices=sl)


if __name__ == "__main__":
    # Self-test with synthetic predictors built from the reference table itself.
    ref = pd.read_csv("mc_reference.csv")

    def make_pred(x_scale=1.0, floor_shift=0.0):
        def pred(xuy):
            out = np.zeros((len(xuy), 2))
            for i, (x, u, y) in enumerate(xuy):
                for s in (1, 2):
                    g = ref[(ref.stage == s) & (np.isclose(ref.u, u)) & (np.isclose(ref.y, y))].sort_values("x")
                    xs = np.concatenate([[0.0], g.x]); ps = np.concatenate([[1.0], g.pd_mc])
                    out[i, s - 1] = np.interp(x / x_scale, xs, ps) + floor_shift * (1 - np.exp(-5 * x))
            return out
        return pred

    print("=== self-test: predictor equal to MC (expect PASS) ===")
    r = validate(make_pred(), verbose=False); print(r["verdict"], r["diagnosis"])
    print("=== self-test: transition squeezed to half width (expect FAIL, TOO SHARP) ===")
    r = validate(make_pred(x_scale=0.5), verbose=False); print(r["verdict"], r["diagnosis"])
    print("=== self-test: floor lowered by 0.05 (expect FAIL, FLOOR OFF / BELOW LOWER BOUND) ===")
    r = validate(make_pred(floor_shift=-0.05), verbose=False); print(r["verdict"], r["diagnosis"])

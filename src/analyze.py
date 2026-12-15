"""
Fit the scaling laws to our runs, compare ways of choosing the mixture h,
and produce every table and figure in the README.

Conditions compared (ways to choose h for a new, larger budget):
    1. Overfit-aware law (ours): L_fix + eta * h * ln(r)
    2. Repetition-aware law (Sedova et al. 2026, L_fix) fitted on small budgets
    3. Repetition-agnostic law (Shukor et al. 2025 style) fitted the same way
    4. 4-epoch rule (Muennighoff et al. 2023): largest h with r <= 4
    5. Balanced 50/50 mixing heuristic
    6. Target-only training (h = 1, no mixing)

Protocol: for each (model size, target pool) setting, every law is fitted on
the run checkpoints with D_total <= FIT_MAX (budgets 0.5M-4M tokens) and r >= 1
(the law's valid regime, paper Sec. 5), and asked
to choose h at the held-out budget D_EVAL = 8M tokens. Each choice is scored
on the *measured* loss surface at 8M tokens.

Outputs: results/summary.json, results/*.csv, figures/*.png, demo/data.js

Run:  python src/analyze.py
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import basinhopping

import scaling_law as sl

ROOT = Path(__file__).resolve().parent.parent
import os
FIG = Path(os.environ.get("FIG_DIR", ROOT / "figures"))
RES = Path(os.environ.get("RESULTS_DIR", ROOT / "results"))
DEMO = Path(os.environ.get("DEMO_DIR", ROOT / "demo"))
FIT_MAX = 4e6
D_EVAL = 8e6
H_OFFSET = 0.005          # x-coordinate log10(h + offset) so h = 0 can be plotted / interpolated

plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False})
COL = {"overfit_aware": "#0b4f8a", "rep_aware": "#1b7f79", "rep_agnostic": "#d1495b", "four_epoch": "#edae49",
       "balanced": "#7a6fb0", "target_only": "#555555"}
LABEL = {"overfit_aware": "Overfit-aware law (ours)", "rep_aware": "Repetition-aware law", "rep_agnostic": "Repetition-agnostic law",
         "four_epoch": "4-epoch rule", "balanced": "50/50 mix", "target_only": "Target only"}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_runs() -> pd.DataFrame:
    rows = []
    for f in glob.glob(str(RES / "runs" / "*.jsonl")):
        rows += [json.loads(l) for l in open(f)]
    df = pd.DataFrame(rows)
    df["D_total"] = df["D_total"].astype(float)
    # Snap the checkpoint to its nominal budget (a run stops at the first step past it)
    df["budget"] = df["D_total"].apply(lambda d: min([0.5e6, 1e6, 2e6, 4e6, 8e6], key=lambda b: abs(b - d)))
    return df


# ---------------------------------------------------------------------------
# Law fitting (Eq. 5.4: weighted Huber, basin hopping)
# ---------------------------------------------------------------------------
# Three laws. Parameters are kept as plain dicts so all three share one fitter.
#   rep_aware     L = E + A / D_eff^alpha + gamma*h                (Sedova et al. 2026)
#   rep_agnostic  same, but D_eff = (1-h) D + tau*h*D              (Shukor et al. 2025 style)
#   overfit_aware rep_aware + eta * h * ln(r)                       (our extension)
# The extra term lets predicted loss *rise* with training at a fixed h once the
# target set has been repeated many times; the original law cannot, because
# D_eff only grows with D (see README, Discussion).
LAWS = ("rep_aware", "rep_agnostic", "overfit_aware")
POS = ["E", "A", "alpha", "r1", "tau"]          # fitted in log space


def unpack(kind, theta) -> dict:
    p = {k: float(np.exp(t)) for k, t in zip(POS, theta[:5])}
    p["gamma"] = float(theta[5])
    if kind == "overfit_aware":
        p["eta"] = float(np.exp(theta[6]))
    return p


def _fixed(p):
    return sl.FixedParams(**{k: p[k] for k in ["E", "A", "alpha", "r1", "tau", "gamma"]})


def law_predict(kind, h, D, Dt, p: dict):
    h = np.asarray(h, float)
    if kind == "rep_agnostic":
        return sl.baseline_repetition_agnostic(h, D, Dt, _fixed(p))
    L = sl.loss_fixed(h, D, Dt, _fixed(p))
    if kind == "overfit_aware":
        r = h * np.asarray(D, float) / np.asarray(Dt, float)
        L = L + p["eta"] * h * np.log(np.maximum(r, 1.0))
    return L


def fit_law(kind, h, D, Dt, y, n_restarts=60, seed=0):
    h, D, Dt, y = (np.asarray(a, float) for a in (h, D, Dt, y))
    w = sl.fit_weights(h, D, Dt)
    w = w / w.sum()

    def obj(theta):
        if np.any(np.abs(theta) > 30):
            return 1e6
        with np.errstate(all="ignore"):
            pred = law_predict(kind, h, D, Dt, unpack(kind, theta))
        if not np.all(np.isfinite(pred)):
            return 1e6
        return float(np.sum(w * sl.huber(y - pred, 1e-3)))

    x0 = [np.log(max(y.min() - 0.5, 0.2)), np.log(30.0), np.log(0.25), np.log(5.0), np.log(3.0), 0.0]
    if kind == "overfit_aware":
        x0.append(np.log(0.1))
    res = basinhopping(obj, np.array(x0), niter=n_restarts, seed=seed, stepsize=0.7,
                       minimizer_kwargs={"method": "L-BFGS-B"})
    return unpack(kind, res.x), float(res.fun)


def law_h_star(kind, p, D, Dt):
    """argmin_h over the law's valid regime r >= 1 (paper Sec. 5 / Eq. 6.1)."""
    hs = sl.h_grid(D, Dt, 3000)
    with np.errstate(all="ignore"):
        L = law_predict(kind, hs, D, Dt, p)
    i = int(np.nanargmin(L))
    return float(hs[i]), hs, L


# ---------------------------------------------------------------------------
# Measured loss surface and the scoring metrics
# ---------------------------------------------------------------------------
class Surface:
    """Measured target loss L(h, D) for one setting, interpolated in
    (log10(h + offset), log D). Only seed-0 runs of the main grid."""

    def __init__(self, sub: pd.DataFrame):
        piv = sub.pivot_table(index="h", columns="budget", values="target_loss")
        self.h = piv.index.values.astype(float)
        self.D = piv.columns.values.astype(float)
        self.L = piv.values
        self.xh = np.log10(self.h + H_OFFSET)

    def at(self, h, D):
        col = np.array([np.interp(np.log10(h + H_OFFSET), self.xh, self.L[:, j])
                        for j in range(len(self.D))])
        return float(np.interp(np.log(D), np.log(self.D), col))

    def best(self, D):
        hs = np.linspace(self.xh.min(), self.xh.max(), 400)
        vals = [self.at(10**x - H_OFFSET, D) for x in hs]
        i = int(np.argmin(vals))
        return max(10**hs[i] - H_OFFSET, 0.0), vals[i]

    def wasted_fraction(self, h, D=D_EVAL):
        """Share of the budget the oracle-h would not have needed to reach the
        loss obtained at h (paper Table 2 metric, on our measured surface)."""
        target = self.at(h, D)
        for d in np.geomspace(self.D.min(), D, 300):
            if self.best(d)[1] <= target + 1e-9:
                return float((D - d) / D)
        return 0.0


def weighted_r2(y, pred, w):
    return sl.weighted_r2(y, pred, w)


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------
def main():
    FIG.mkdir(exist_ok=True)
    df = load_runs()
    main_grid = df[df.seed == 0].copy()
    df.to_csv(RES / "all_checkpoints.csv", index=False)

    settings = sorted(main_grid.groupby(["size", "d_target"]).groups.keys(),
                      key=lambda k: (k[0] != "S", k[1]))
    summary = {"settings": [], "noise": {}, "fits": {}}
    method_rows, fit_rows = [], []
    demo = {"settings": []}

    for size, dt in settings:
        sub = main_grid[(main_grid["size"] == size) & (main_grid.d_target == dt)]
        surf = Surface(sub)
        r = sub.h * sub.budget / sub.d_target
        fit = sub[(sub.budget <= FIT_MAX) & (r >= 1)]          # law is defined for r >= 1 only
        held = sub[(sub.budget == D_EVAL) & (r >= 1)]
        key = f"{size}_{dt}"
        params, choices = {}, {}
        for kind in LAWS:
            p, obj = fit_law(kind, fit.h, fit.budget, fit.d_target, fit.target_loss)
            params[kind] = p
            w_fit = sl.fit_weights(fit.h.values, fit.budget.values, float(dt))
            w_held = sl.fit_weights(held.h.values, held.budget.values, float(dt))
            r2_fit = weighted_r2(fit.target_loss, law_predict(kind, fit.h.values, fit.budget.values, dt, p), w_fit)
            r2_held = weighted_r2(held.target_loss, law_predict(kind, held.h.values, held.budget.values, dt, p), w_held)
            mae_held = float(np.mean(np.abs(held.target_loss - law_predict(kind, held.h.values, held.budget.values, dt, p))))
            choices[kind] = law_h_star(kind, p, D_EVAL, dt)[0]
            fit_rows.append(dict(setting=key, size=size, d_target=dt, law=kind,
                                 wR2_fit=r2_fit, wR2_heldout_8M=r2_held, MAE_heldout_8M=mae_held,
                                 n_fit_points=len(fit), **p))
            summary["fits"][f"{key}_{kind}"] = p
        choices["four_epoch"] = float(sl.muennighoff_rule_h(D_EVAL, dt))
        choices["balanced"] = 0.5
        choices["target_only"] = 1.0

        h_best, L_best = surf.best(D_EVAL)
        for m, h in choices.items():
            Lm = surf.at(h, D_EVAL)
            method_rows.append(dict(setting=key, size=size, d_target=dt, method=m,
                                    h_chosen=h, r_chosen=h * D_EVAL / dt,
                                    loss=Lm, excess_loss=Lm - L_best,
                                    wasted_compute=surf.wasted_fraction(h)))
        # empirical optimum per budget (for the r* vs budget figure)
        emp = []
        for D in surf.D:
            hb, lb = surf.best(D)
            hl = law_h_star("rep_aware", params["rep_aware"], D, dt)[0]
            ho = law_h_star("overfit_aware", params["overfit_aware"], D, dt)[0]
            emp.append(dict(D=D, h_emp=hb, r_emp=hb * D / dt, loss_emp=lb,
                            h_law=hl, r_law=hl * D / dt, h_ext=ho, r_ext=ho * D / dt))
        summary["settings"].append(dict(setting=key, size=size, d_target=dt, N=int(sub.N.iloc[0]),
                                        h_best_8M=h_best, r_best_8M=h_best * D_EVAL / dt,
                                        loss_best_8M=L_best, optimum_by_budget=emp))
        demo["settings"].append(dict(
            key=key, size=size, N=int(sub.N.iloc[0]), d_target=dt,
            params=params,
            measured=[dict(h=float(r.h), D=float(r.budget), loss=float(r.target_loss),
                           generic=float(r.generic_loss)) for r in sub.itertuples()],
            h_best_8M=h_best))

    methods = pd.DataFrame(method_rows)
    fits = pd.DataFrame(fit_rows)
    methods.to_csv(RES / "method_comparison.csv", index=False)
    fits.to_csv(RES / "law_fits.csv", index=False)

    # run-to-run noise from replicate seeds
    rep = df[(df["size"] == "S") & (df.d_target == 100_000) & df.h.isin([0.05, 0.2, 0.5])]
    noise = rep.groupby(["h", "budget"]).target_loss.agg(["mean", "std", "count"]).reset_index()
    noise.to_csv(RES / "seed_noise.csv", index=False)
    summary["noise"] = {"median_std": float(noise["std"].median()),
                        "max_std": float(noise["std"].max())}
    summary["methods"] = method_rows
    summary["law_fits"] = fit_rows
    (RES / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    DEMO.mkdir(exist_ok=True)
    (DEMO / "data.js").write_text("window.RESULTS = " + json.dumps(demo) + ";\n")

    make_figures(main_grid, summary, methods, fits, df)
    pd.set_option("display.width", 160)
    print(methods.round(3).to_string(index=False))
    print(fits[["setting", "law", "n_fit_points", "wR2_fit", "wR2_heldout_8M", "MAE_heldout_8M", "r1", "tau", "gamma"]].round(3).to_string(index=False))
    print("noise", summary["noise"])


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def make_figures(grid, summary, methods, fits, df):
    settings = summary["settings"]
    fitp = summary["fits"]
    budgets = sorted(grid.budget.unique())
    cmap = plt.get_cmap("viridis")

    # 1. Loss vs h at every budget, measured (dots) vs each fitted law (lines)
    for kind in ("rep_aware", "overfit_aware"):
        fig, axes = plt.subplots(1, len(settings), figsize=(4.2 * len(settings), 3.6), sharey=False)
        for ax, s in zip(np.atleast_1d(axes), settings):
            sub = grid[(grid["size"] == s["size"]) & (grid.d_target == s["d_target"])]
            p = fitp[f"{s['setting']}_{kind}"]
            for i, D in enumerate(budgets):
                c = cmap(i / max(1, len(budgets) - 1))
                pts = sub[sub.budget == D].sort_values("h")
                ax.plot(np.log10(pts.h + H_OFFSET), pts.target_loss, "o", color=c, ms=4,
                        mfc="white" if D == D_EVAL else c, label=f"{D/1e6:g}M tok")
                hs = sl.h_grid(D, s["d_target"], 300)          # law's valid regime r >= 1
                ax.plot(np.log10(hs + H_OFFSET), law_predict(kind, hs, D, s["d_target"], p), color=c,
                        lw=1.2, ls="--" if D == D_EVAL else "-")
            ticks = [0, 0.01, 0.05, 0.2, 0.5, 1]
            ax.set_xticks(np.log10(np.array(ticks) + H_OFFSET), [f"{t:g}" for t in ticks])
            ax.set_xlabel("target share h")
            ax.set_ylim(min(sub.target_loss) - 0.1, min(max(sub.target_loss) + 0.1, 5.6))
            ax.set_title(f"{s['size']} ({s['N']/1e6:.2f}M params), pool {s['d_target']/1e3:.0f}K")
        np.atleast_1d(axes)[0].set_ylabel("held-out Python loss (nats/byte)")
        np.atleast_1d(axes)[-1].legend(fontsize=7, frameon=False, title="budget", title_fontsize=7)
        fig.suptitle(f"Measured loss (dots) vs {LABEL[kind].lower()} fitted on <=4M tokens "
                     "(lines; dashed = 8M-token extrapolation)", fontsize=10)
        fig.tight_layout()
        fig.savefig(FIG / f"loss_vs_h_{kind}.png", bbox_inches="tight")
        plt.close(fig)

    # 2. Optimal repetitions vs budget: measured vs laws
    fig, axes = plt.subplots(1, len(settings), figsize=(3.3 * len(settings), 3.3), sharey=True)
    for ax, s in zip(np.atleast_1d(axes), settings):
        e = pd.DataFrame(s["optimum_by_budget"])
        ax.plot(e.D / 1e6, e.r_emp, "ko-", label="measured best")
        ax.plot(e.D / 1e6, e.r_law, "x--", color=COL["rep_aware"], label="repetition-aware law")
        ax.plot(e.D / 1e6, e.r_ext, "+--", color=COL["overfit_aware"], label="overfit-aware law")
        ax.axhline(4, color="grey", lw=0.8, ls=":")
        ax.text(0.55, 4.4, "4-epoch rule", color="grey", fontsize=8)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xticks([0.5, 1, 2, 4, 8], ["0.5", "1", "2", "4", "8"])
        ax.set_xticks([], minor=True)
        ax.set_xlabel("training budget (M tokens)")
        ax.set_title(f"{s['size']}, pool {s['d_target']/1e3:.0f}K", fontsize=10)
    np.atleast_1d(axes)[0].set_ylabel("optimal repetitions r*")
    np.atleast_1d(axes)[0].legend(fontsize=7, frameon=False)
    fig.suptitle("Optimal repetition of the scarce data grows with the training budget", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "optimal_r_vs_budget.png", bbox_inches="tight"); plt.close(fig)

    # 3. Method comparison: wasted compute and excess loss
    order = ["overfit_aware", "rep_aware", "rep_agnostic", "four_epoch", "balanced", "target_only"]
    keys = [s["setting"] for s in settings]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    width = 0.8 / len(order)
    for k, m in enumerate(order):
        mm = methods[methods.method == m].set_index("setting").loc[keys]
        x = np.arange(len(keys)) + (k - len(order) / 2 + 0.5) * width
        axes[0].bar(x, 100 * mm.wasted_compute, width, color=COL[m], label=LABEL[m])
        axes[1].bar(x, mm.excess_loss, width, color=COL[m])
    for ax, t in zip(axes, ["compute wasted at 8M tokens (%)", "excess loss vs best h (nats/byte)"]):
        ax.set_xticks(np.arange(len(keys)), [k.replace("_", " / ").replace("00000", "00K").replace("100K", "100K") for k in keys])
        ax.set_title(t, fontsize=10)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=6, fontsize=8,
               frameon=False, bbox_to_anchor=(0.5, -0.06))
    if "noise" in summary and summary["noise"].get("median_std"):
        axes[1].axhline(summary["noise"]["median_std"], color="k", lw=0.8, ls=":")
        axes[1].text(-0.4, summary["noise"]["median_std"] * 1.1, "seed noise (median sd)", fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "method_comparison.png", bbox_inches="tight"); plt.close(fig)

    # 4. Predicted vs measured (fit points and held-out 8M) for each law
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9), sharex=True, sharey=True)
    for ax, kind in zip(axes, ["rep_aware", "rep_agnostic", "overfit_aware"]):
        for j, s in enumerate(settings):
            sub = grid[(grid["size"] == s["size"]) & (grid.d_target == s["d_target"])]
            sub = sub[sub.h * sub.budget / sub.d_target >= 1]
            p = fitp[f"{s['setting']}_{kind}"]
            pred = law_predict(kind, sub.h.values, sub.budget.values, s["d_target"], p)
            held = sub.budget.values == D_EVAL
            c = plt.get_cmap("tab10")(j)
            ax.scatter(sub.target_loss[~held], pred[~held], s=10, color=c, alpha=0.5)
            ax.scatter(sub.target_loss[held], pred[held], s=30, color=c, marker="*", label=f"{s['size']}/{s['d_target']/1e3:.0f}K")
        lo, hi = 1.4, 5.8
        ax.plot([lo, hi], [lo, hi], "k:", lw=0.8)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        mae = fits[fits.law == kind].MAE_heldout_8M.median()
        ax.set_title(f"{LABEL[kind]}\nmedian held-out MAE = {mae:.2f}", fontsize=10)
        ax.set_xlabel("measured loss")
    axes[0].set_ylabel("predicted loss"); axes[0].legend(fontsize=7, frameon=False)
    fig.text(0.5, -0.02, "dots: fit points (<=4M tokens) · stars: held-out 8M-token checkpoints · only r >= 1", ha="center", fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "pred_vs_measured.png", bbox_inches="tight"); plt.close(fig)

    # 5. Trade-off: English loss rises with h
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for j, s in enumerate(settings):
        sub = grid[(grid["size"] == s["size"]) & (grid.d_target == s["d_target"]) & (grid.budget == D_EVAL)].sort_values("h")
        c = plt.get_cmap("tab10")(j)
        ax.plot(np.log10(sub.h + H_OFFSET), sub.generic_loss, "o-", color=c, ms=3, label=f"{s['size']}/{s['d_target']/1e3:.0f}K English")
        ax.plot(np.log10(sub.h + H_OFFSET), sub.target_loss, "s--", color=c, ms=3, alpha=0.6)
    ticks = [0, 0.01, 0.05, 0.2, 0.5, 1]
    ax.set_xticks(np.log10(np.array(ticks) + H_OFFSET), [f"{t:g}" for t in ticks])
    ax.set_xlabel("target share h"); ax.set_ylabel("loss at 8M tokens (nats/byte)")
    ax.set_title("English loss (solid) vs Python loss (dashed)")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "tradeoff_english_vs_python.png", bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    main()

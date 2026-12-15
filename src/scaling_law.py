"""
Repetition-aware mixture scaling law
====================================

A documented, dependency-light implementation of the scaling law from

    Sedova, Seto, Schluter & Ablin (2026).
    "Scaling Laws for Mixture Pretraining Under Data Constraints."
    arXiv:2605.12715.

Setting (paper Section 3)
-------------------------
Two data sources are mixed during pretraining of a decoder-only transformer:

* a **target** source that is scarce: ``D_target`` unique tokens
  (e.g. 50M tokens of German, or of math web pages), and
* a **generic** source that is effectively unlimited (e.g. English web text),
  so it never repeats.

Every training sequence is drawn from the target source with probability
``h`` and from the generic source with probability ``1 - h``. Over a training
run of ``D_total`` tokens the target set is therefore seen

    r = h * D_total / D_target                                   (Eq. 3.1)

times. The question the law answers: *which h minimises loss on the target
domain*, given ``D_total``, ``D_target`` and model size ``N``?

What is in this module
----------------------
* ``repetitions``          -- Eq. 3.1
* ``rho``                  -- Eq. 5.1, diminishing value of repeated passes
* ``effective_data``       -- Eq. 5.2
* ``loss_fixed``           -- Eq. 5.3 (left),  L_fix,  one model size
* ``loss_size``            -- Eq. 5.3 (right), L_size, model size as an input
* ``optimal_mixture``      -- Eq. 6.1, grid search for h*
* ``baseline_*``           -- the comparison formulas of Section 6
* ``fit_scaling_law``      -- Eq. 5.4, weighted-Huber fit with basin hopping
* ``wasted_token_fraction``-- the Table 2 metric

Only NumPy is needed for the law itself; SciPy is needed only for fitting.

Important caveat
----------------
The paper does **not** publish its fitted parameter values or code. The
parameters in ``DEFAULT_PARAMS`` were calibrated by us (see
``calibrate.py``) so the law reproduces the behaviour the paper reports
(optimal repetition around 15-20, loss ranges in Figs. 2 and 6). They are
illustrative, not the authors' numbers.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Callable, Iterable, Sequence

import numpy as np

ArrayLike = float | np.ndarray


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
@dataclass
class SizeParams:
    """The nine fitted parameters of L_size (paper Eq. 5.3, right).

    E      irreducible loss of the target domain
    C, beta  capacity term C / N**beta: what a bigger transformer buys you
    B, delta data term coefficient is A(N) = B * N**delta. delta > 0 means a
             bigger model is *more* sensitive to running out of data, which is
             how the law encodes "larger models overfit faster" (Fig. 5).
    alpha  Chinchilla-style data exponent on effective data
    r1     repetition scale: roughly how many *extra* passes still carry value
    tau    value of one target token relative to one generic token
    gamma  coefficient of the linear term gamma * h
    """

    E: float
    C: float
    beta: float
    B: float
    delta: float
    alpha: float
    r1: float
    tau: float
    gamma: float

    def at_size(self, N: float) -> "FixedParams":
        """Collapse L_size to L_fix at a given model size N.

        The paper notes L_size reduces exactly to L_fix with
        A = B * N**delta and E_fix = E + C / N**beta.
        """
        return FixedParams(
            E=self.E + self.C / N**self.beta,
            A=self.B * N**self.delta,
            alpha=self.alpha,
            r1=self.r1,
            tau=self.tau,
            gamma=self.gamma,
        )

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class FixedParams:
    """The six fitted parameters of L_fix (paper Eq. 5.3, left)."""

    E: float
    A: float
    alpha: float
    r1: float
    tau: float
    gamma: float

    def to_dict(self) -> dict:
        return asdict(self)


# Calibrated by calibrate.py -- see the module docstring caveat.
# Token counts are raw tokens (not billions), N is non-embedding parameters.
DEFAULT_PARAMS = SizeParams(
    E=1.300853, C=615.518591, beta=0.417493, B=285.366372, delta=0.009296,
    alpha=0.238307, r1=5.422629, tau=67.844949, gamma=0.108984,
)  # same values as calibrated_params.json; that file wins if present


# ---------------------------------------------------------------------------
# Core equations
# ---------------------------------------------------------------------------
def repetitions(h: ArrayLike, D_total: ArrayLike, D_target: ArrayLike) -> ArrayLike:
    """Eq. 3.1 -- how many times the unique target tokens are seen.

    >>> repetitions(0.019, 53.9e9, 50e6)   # 539M model, 100xN tokens, 50M German
    20.482
    """
    return h * D_total / D_target


def rho(r: ArrayLike, r1: float) -> ArrayLike:
    """Eq. 5.1 -- value of the passes *after the first*, in units of D_target.

    rho(r) = r1 * (1 - exp(-(r - 1) / r1))

    * rho(1) = 0: one pass is just the unique data.
    * for r - 1 << r1, rho(r) ~= r - 1: every extra pass counts in full.
    * as r -> infinity, rho(r) -> r1: further passes add nothing.

    The law is only defined for r >= 1 (target data consumed at least once);
    for r < 1 we use rho = r - 1 so that D_T = r * D_target = tokens actually
    seen, which keeps plots continuous. (Paper Section 5 restricts to r >= 1.)
    """
    r = np.asarray(r, dtype=float)
    return np.where(r >= 1.0, r1 * (1.0 - np.exp(-(r - 1.0) / r1)), r - 1.0)


def target_effective_data(h, D_total, D_target, r1):
    """D_T = D_target * (1 + rho(r)), the target term of Eq. 5.1."""
    r = repetitions(h, D_total, D_target)
    return D_target * (1.0 + rho(r, r1))


def effective_data(h, D_total, D_target, r1, tau):
    """Eq. 5.2 -- D_eff = (1 - h) * D_total + tau * D_T.

    The generic term (1 - h) * D_total never saturates because generic data is
    never repeated. That is the formal reason mixtures tolerate far more
    repetition than single-source training: even when the target term has
    plateaued, D_eff keeps growing through generic tokens.
    """
    return (1.0 - h) * D_total + tau * target_effective_data(h, D_total, D_target, r1)


def loss_fixed(h, D_total, D_target, p: FixedParams):
    """Eq. 5.3 (left) -- L_fix = E + A / D_eff**alpha + gamma * h."""
    D_eff = effective_data(h, D_total, D_target, p.r1, p.tau)
    return p.E + p.A / D_eff**p.alpha + p.gamma * h


def loss_size(h, D_total, D_target, N, p: SizeParams):
    """Eq. 5.3 (right) -- L_size = E + C/N**beta + B*N**delta / D_eff**alpha + gamma*h."""
    D_eff = effective_data(h, D_total, D_target, p.r1, p.tau)
    return (
        p.E
        + p.C / N**p.beta
        + p.B * N**p.delta / D_eff**p.alpha
        + p.gamma * h
    )


# ---------------------------------------------------------------------------
# Baselines from Section 6 / Appendix J (simplified, single model size)
# ---------------------------------------------------------------------------
def baseline_repetition_agnostic(h, D_total, D_target, p: FixedParams):
    """Shukor et al. (2025)-style: repeated target tokens count as if unique.

    D_eff = (1 - h) * D_total + tau * h * D_total. Because nothing saturates,
    every repeat looks like fresh data, so this formula recommends far too much
    target data (with our calibrated parameters: h ~ 79%, r ~ 850, versus
    h* ~ 2% from the repetition-aware law for 539M / 50M German tokens).
    """
    D_eff = (1.0 - h) * D_total + p.tau * h * D_total
    return p.E + p.A / D_eff**p.alpha + p.gamma * h


def muennighoff_rule_h(D_total, D_target, max_epochs: float = 4.0):
    """The single-source rule of thumb: repeat the scarce data at most ~4 times.

    Returns the largest h that keeps r <= max_epochs (capped at 1).
    """
    return np.minimum(1.0, max_epochs * D_target / D_total)


# ---------------------------------------------------------------------------
# Using the law: optimal mixture (Eq. 6.1)
# ---------------------------------------------------------------------------
def h_grid(D_total, D_target, n: int = 4000, r_min: float = 1.0):
    """Log-spaced grid of h values with r >= r_min (the law's valid regime)."""
    h_lo = min(1.0, r_min * D_target / D_total)
    return np.geomspace(max(h_lo, 1e-5), 1.0, n)


def optimal_mixture(
    D_total: float,
    D_target: float,
    params: FixedParams | SizeParams,
    N: float | None = None,
    n_grid: int = 4000,
) -> dict:
    """Eq. 6.1 -- h* = argmin_h L(D_total, h, D_target), by grid search.

    Pass a ``FixedParams`` (L_fix) or a ``SizeParams`` plus ``N`` (L_size).
    Returns h*, the implied r*, and the predicted loss.
    """
    if isinstance(params, SizeParams):
        if N is None:
            raise ValueError("L_size needs a model size N")
        params = params.at_size(N)
    hs = h_grid(D_total, D_target, n_grid)
    losses = loss_fixed(hs, D_total, D_target, params)
    i = int(np.argmin(losses))
    return {
        "h_star": float(hs[i]),
        "r_star": float(repetitions(hs[i], D_total, D_target)),
        "loss": float(losses[i]),
        "h_grid": hs,
        "loss_grid": losses,
    }


def near_optimal_band(D_total, D_target, params: FixedParams, compute_slack=0.10):
    """Range of h that is 'good enough', in the spirit of the paper's
    10% compute confidence band (Section 7): every h whose predicted loss is
    no worse than the best loss reachable with ``compute_slack`` less compute.
    """
    best_full = optimal_mixture(D_total, D_target, params)
    best_less = optimal_mixture((1 - compute_slack) * D_total, D_target, params)
    hs, ls = best_full["h_grid"], best_full["loss_grid"]
    ok = hs[ls <= best_less["loss"]]
    if ok.size == 0:
        return best_full["h_star"], best_full["h_star"]
    return float(ok.min()), float(ok.max())


# ---------------------------------------------------------------------------
# Fitting (Eq. 5.4)
# ---------------------------------------------------------------------------
def huber(x: np.ndarray, delta: float = 1e-3) -> np.ndarray:
    """Huber loss: quadratic near zero, linear in the tails (robust to outliers)."""
    a = np.abs(x)
    return np.where(a <= delta, 0.5 * x**2, delta * (a - 0.5 * delta))


def fit_weights(h, D_total, D_target, eps: float = 0.01) -> np.ndarray:
    """Paper's observation weights: w_i = max(r_i * h_i, eps).

    Emphasises the high-repetition, high-fraction runs where formulas differ.
    """
    return np.maximum(repetitions(h, D_total, D_target) * h, eps)


# Positive parameters are optimised in log-space; gamma may take either sign.
_FIX_NAMES = ["E", "A", "alpha", "r1", "tau", "gamma"]
_FIX_LOG = {"E": True, "A": True, "alpha": True, "r1": True, "tau": True, "gamma": False}


def _unpack_fixed(theta):
    vals = {}
    for name, t in zip(_FIX_NAMES, theta):
        vals[name] = float(np.exp(t)) if _FIX_LOG[name] else float(t)
    return FixedParams(**vals)


def fit_scaling_law(
    h: Sequence[float],
    D_total: Sequence[float],
    D_target: Sequence[float],
    loss: Sequence[float],
    n_restarts: int = 100,
    huber_delta: float = 1e-3,
    seed: int = 0,
) -> tuple[FixedParams, float]:
    """Fit L_fix to observed runs (Eq. 5.4).

    theta_hat = argmin_theta  sum_i  w_i * Huber(loss_i - L_theta(D_total_i, h_i, D_target_i))

    Following the paper (which follows Shukor et al. 2025) we use SciPy's
    basin-hopping with ``n_restarts`` hops to escape poor local minima.
    Returns the fitted parameters and the final objective value.
    """
    from scipy.optimize import basinhopping

    h = np.asarray(h, float)
    Dt = np.asarray(D_total, float)
    Dx = np.asarray(D_target, float)
    y = np.asarray(loss, float)
    w = fit_weights(h, Dt, Dx)
    w = w / w.sum()

    def objective(theta):
        p = _unpack_fixed(theta)
        pred = loss_fixed(h, Dt, Dx, p)
        if not np.all(np.isfinite(pred)):
            return 1e6
        return float(np.sum(w * huber(y - pred, huber_delta)))

    # A sensible starting point: E just below the best loss, Chinchilla-ish alpha.
    x0 = np.array([np.log(max(y.min() - 0.3, 0.1)), np.log(50.0), np.log(0.25),
                   np.log(5.0), np.log(3.0), 0.0])
    res = basinhopping(
        objective, x0, niter=n_restarts, seed=seed,
        minimizer_kwargs={"method": "L-BFGS-B"},
    )
    return _unpack_fixed(res.x), float(res.fun)


def weighted_r2(y_true, y_pred, w) -> float:
    """The wR^2 metric of Table 1 (weighted coefficient of determination)."""
    y_true, y_pred, w = map(lambda a: np.asarray(a, float), (y_true, y_pred, w))
    mean = np.sum(w * y_true) / np.sum(w)
    ss_res = np.sum(w * (y_true - y_pred) ** 2)
    ss_tot = np.sum(w * (y_true - mean) ** 2)
    return float(1.0 - ss_res / ss_tot)


# ---------------------------------------------------------------------------
# Evaluation metric: wasted tokens (Table 2)
# ---------------------------------------------------------------------------
def wasted_token_fraction(
    h_pred: float,
    D_total: float,
    true_loss: Callable[[float, float], float],
    h_grid_vals: Iterable[float],
    n_budget: int = 400,
) -> float:
    """Fraction of compute wasted by training at h_pred instead of the oracle.

    ``true_loss(h, D)`` is the *empirical* loss surface (in the paper,
    interpolated from real runs). We find the smallest budget D' at which the
    best-h oracle already matched the loss obtained at h_pred with D_total,
    and return (D_total - D') / D_total.
    """
    target = true_loss(h_pred, D_total)
    hs = np.asarray(list(h_grid_vals))
    for D in np.linspace(D_total / n_budget, D_total, n_budget):
        if min(true_loss(hh, D) for hh in hs) <= target:
            return float((D_total - D) / D_total)
    return 0.0


# ---------------------------------------------------------------------------
# Load calibrated parameters if available
# ---------------------------------------------------------------------------
def _load_calibrated():
    import json
    import os

    path = os.path.join(os.path.dirname(__file__), "calibrated_params.json")
    if os.path.exists(path):
        with open(path) as f:
            return SizeParams(**json.load(f))
    return DEFAULT_PARAMS


DEFAULT_PARAMS = _load_calibrated()


if __name__ == "__main__":
    # Worked example from the talk: 539M model, ~100 x N tokens, 50M German tokens.
    N = 539e6
    D_total = 100 * N
    D_target = 50e6
    res = optimal_mixture(D_total, D_target, DEFAULT_PARAMS, N=N)
    print(f"N = {N/1e6:.0f}M, D_total = {D_total/1e9:.1f}B, D_target = {D_target/1e6:.0f}M")
    print(f"  h* = {res['h_star']:.2%}   r* = {res['r_star']:.1f}   predicted loss = {res['loss']:.3f}")
    print(f"  4-epoch rule would use h = {muennighoff_rule_h(D_total, D_target):.2%}")

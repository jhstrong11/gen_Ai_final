"""Sanity checks.  Run:  python -m pytest tests -q"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import scaling_law as sl  # noqa: E402
from model import GPT, config_for  # noqa: E402
from train import MixtureSampler  # noqa: E402


def test_sampler_repetition_matches_eq_3_1():
    """After D tokens, the target pool is seen r = h * D / D_target times."""
    ctx, h, B = 16, 0.25, 64
    generic = np.zeros(600_000, dtype=np.uint8)
    pool = np.ones(17 * 100, dtype=np.uint8)            # exactly 100 windows of ctx+1
    s = MixtureSampler(generic, pool, h, ctx, seed=0)
    steps = 500
    for _ in range(steps):
        s.batch(B)
    D = steps * B * ctx
    r_expected = h * D / (100 * ctx)
    r_actual = s.target_seqs / 100
    assert abs(r_actual - r_expected) / r_expected < 0.05
    assert not s.generic_wrapped                          # generic data never repeats


def test_sampler_extremes():
    g = np.zeros(10_000, dtype=np.uint8)
    t = np.ones(1_000, dtype=np.uint8)
    x, _ = MixtureSampler(g, t, 0.0, 8, 0).batch(32)
    assert (x == 0).all()
    x, _ = MixtureSampler(g, t, 1.0, 8, 0).batch(32)
    assert (x == 1).all()


def test_model_forward_and_param_counts():
    for size in ("S", "M"):
        m = GPT(config_for(size))
        x = torch.randint(0, 256, (2, 128))
        loss = m(x, x)
        assert loss.item() > 0
    assert GPT(config_for("S")).n_params() < GPT(config_for("M")).n_params()


def test_rho_limits():
    assert sl.rho(1.0, 6.0) == 0.0
    assert abs(sl.rho(1e4, 6.0) - 6.0) < 1e-6


def test_agnostic_law_never_saturates():
    """Without the rho discount, more target always looks like more data."""
    p = sl.FixedParams(E=1.5, A=40, alpha=0.25, r1=5, tau=5, gamma=0.0)
    hs = np.array([0.1, 0.5, 0.9])
    L = sl.baseline_repetition_agnostic(hs, 8e6, 1e5, p)
    assert np.all(np.diff(L) < 0)

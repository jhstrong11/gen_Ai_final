"""
Train one model on a two-source mixture and log target / generic validation
loss at a series of token budgets.

Mixture sampler (paper Sec. 3): every training sequence comes from the target
pool with probability h, otherwise from the generic stream.

* The generic stream is read sequentially from a random start, so generic
  tokens are never repeated (the "unlimited" source).
* The target pool (the first D_target tokens of data/target_train.bin) is cut
  into non-overlapping windows that are visited in a fresh random order each
  epoch, so after D tokens of training the pool has been seen exactly
  r = h * D / D_target times (Eq. 3.1), up to sampling noise.

Learning rate is constant after a short warm-up, as in the paper. That makes
an intermediate checkpoint a valid stand-in for a shorter run, so a single run
gives the loss at every budget in ``--budgets``.

Example:
    python src/train.py --size S --h 0.1 --d_target 200000 --budgets 1e6,2e6,4e6
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from model import GPT, config_for

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def load(name: str) -> np.ndarray:
    return np.fromfile(DATA / f"{name}.bin", dtype=np.uint8)


class MixtureSampler:
    def __init__(self, generic, target_pool, h, ctx, seed):
        self.g = generic
        self.t = target_pool
        self.h = h
        self.L = ctx + 1
        self.rng = np.random.default_rng(seed)
        self.g_ptr = int(self.rng.integers(0, 1000))
        self.n_win = len(target_pool) // self.L
        self.t_order = self.rng.permutation(self.n_win) if self.n_win else None
        self.t_ptr = 0
        self.target_seqs = 0
        self.generic_wrapped = False

    def _generic(self):
        if self.g_ptr + self.L > len(self.g):
            self.g_ptr = 0
            self.generic_wrapped = True          # would mean generic repeats; we size runs to avoid it
        s = self.g[self.g_ptr:self.g_ptr + self.L]
        self.g_ptr += self.L
        return s

    def _target(self):
        if self.t_ptr == self.n_win:
            self.t_order = self.rng.permutation(self.n_win)
            self.t_ptr = 0
        i = self.t_order[self.t_ptr] * self.L
        self.t_ptr += 1
        self.target_seqs += 1
        return self.t[i:i + self.L]

    def batch(self, B):
        is_t = self.rng.random(B) < self.h
        rows = [self._target() if f else self._generic() for f in is_t]
        x = torch.from_numpy(np.stack(rows).astype(np.int64))
        return x[:, :-1], x[:, 1:]


def eval_windows(arr, ctx, n, seed=0):
    """Fixed, evenly spaced validation windows (same for every run)."""
    L = ctx + 1
    starts = np.linspace(0, len(arr) - L - 1, n).astype(int)
    x = torch.from_numpy(np.stack([arr[s:s + L] for s in starts]).astype(np.int64))
    return x[:, :-1], x[:, 1:]


@torch.no_grad()
def evaluate(model, xy, bs=128):
    model.eval()
    x, y = xy
    tot = 0.0
    for i in range(0, len(x), bs):
        tot += model(x[i:i + bs], y[i:i + bs]).item() * len(x[i:i + bs])
    model.train()
    return tot / len(x)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="S")
    ap.add_argument("--h", type=float, required=True)
    ap.add_argument("--d_target", type=int, required=True)
    ap.add_argument("--budgets", default="0.5e6,1e6,2e6,4e6")
    ap.add_argument("--ctx", type=int, default=128)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--n_eval", type=int, default=400)
    ap.add_argument("--out", default=str(ROOT / "results" / "runs"))
    a = ap.parse_args(argv)

    if a.threads:
        torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    budgets = sorted(int(float(b)) for b in a.budgets.split(","))

    generic, g_val = load("generic_train"), load("generic_val")
    pool, t_val = load("target_train")[: a.d_target], load("target_val")
    sampler = MixtureSampler(generic, pool, a.h, a.ctx, seed=a.seed + 17)
    ev_t = eval_windows(t_val, a.ctx, a.n_eval)
    ev_g = eval_windows(g_val, a.ctx, a.n_eval)

    model = GPT(config_for(a.size, a.ctx))
    N = model.n_params()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
    tok_per_step = a.batch * a.ctx

    name = f"{a.size}_dt{a.d_target}_h{a.h:g}_s{a.seed}"
    os.makedirs(a.out, exist_ok=True)
    out_path = Path(a.out) / f"{name}.jsonl"
    rows = []
    step, seen, t0, bi = 0, 0, time.time(), 0
    while bi < len(budgets):
        lr = a.lr * min(1.0, (step + 1) / a.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = sampler.batch(a.batch)
        loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        seen += tok_per_step
        if seen >= budgets[bi]:
            target_tokens_seen = sampler.target_seqs * a.ctx
            row = dict(
                run=name, size=a.size, N=N, h=a.h, d_target=a.d_target, seed=a.seed,
                D_total=seen, step=step,
                r_nominal=a.h * seen / a.d_target,
                r_actual=target_tokens_seen / a.d_target,
                target_loss=evaluate(model, ev_t),
                generic_loss=evaluate(model, ev_g),
                train_loss=loss.item(),
                generic_wrapped=sampler.generic_wrapped,
                seconds=round(time.time() - t0, 1),
            )
            rows.append(row)
            print(json.dumps(row), flush=True)
            bi += 1
    with open(out_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()

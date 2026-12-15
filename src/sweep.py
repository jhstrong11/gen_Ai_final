"""
Run the full experimental grid in parallel CPU worker processes.

Grid (main sweep):
    model size  : S (~0.34M non-embedding params), M (~1.24M)
    target pool : D_target = 100K and 400K tokens of Python code
    mixture h   : 0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0
    budgets     : 0.5M, 1M, 2M, 4M, 8M tokens (checkpoints of one constant-LR run)
Replicates:
    3 extra seeds for S / 100K at h = 0.05, 0.2, 0.5 (to measure run-to-run noise)

Finished runs (results/runs/*.jsonl) are skipped, so the sweep can be resumed.

Run:  python src/sweep.py --workers 6 --threads 2
"""

from __future__ import annotations

import argparse
import itertools
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "results" / "runs"

H_GRID = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]
POOLS = [100_000, 400_000]
SIZES = ["M", "S"]                      # bigger first so the slow jobs start early
BUDGETS = "0.5e6,1e6,2e6,4e6,8e6"


def jobs():
    out = []
    for size, dt, h in itertools.product(SIZES, POOLS, H_GRID):
        out.append(dict(size=size, d_target=dt, h=h, seed=0))
    for seed, h in itertools.product([1, 2, 3], [0.05, 0.2, 0.5]):
        out.append(dict(size="S", d_target=100_000, h=h, seed=seed))
    return out


def run(job, threads):
    name = f"{job['size']}_dt{job['d_target']}_h{job['h']:g}_s{job['seed']}"
    if (RUNS / f"{name}.jsonl").exists():
        return name, "skipped", 0.0
    t0 = time.time()
    cmd = [sys.executable, str(ROOT / "src" / "train.py"),
           "--size", job["size"], "--h", str(job["h"]), "--d_target", str(job["d_target"]),
           "--seed", str(job["seed"]), "--budgets", BUDGETS, "--threads", str(threads)]
    log = ROOT / "results" / "logs" / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
    return name, "ok" if rc == 0 else f"FAILED rc={rc}", time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    js = jobs()
    print(f"{len(js)} jobs, {a.workers} workers x {a.threads} threads", flush=True)
    done = 0
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        for name, status, secs in ex.map(lambda j: run(j, a.threads), js):
            done += 1
            print(f"[{done}/{len(js)}] {name}: {status} ({secs:.0f}s, elapsed {time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

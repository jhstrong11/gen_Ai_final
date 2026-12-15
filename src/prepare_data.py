"""
Build the two data sources used in every experiment.

* Generic (abundant) source : English Wikipedia text from WikiText-2 (raw).
* Target (scarce) source    : Python source code from the CPython standard
                              library that ships with this interpreter.

Tokenisation is byte-level (vocabulary = 256), so "tokens" below are UTF-8
bytes. This keeps the models tiny (no 50k-row embedding table) and needs no
tokenizer download -- important because every run trains on a laptop CPU.

Outputs (in data/):
    generic_train.bin   uint8, English training stream (never repeated)
    generic_val.bin     uint8, English validation text
    target_train.bin    uint8, Python code pool; experiments use a prefix of
                        it of length D_target (the "scarce" budget)
    target_val.bin      uint8, held-out Python files (disjoint from the pool)
    data_manifest.json  sizes and the list of held-out files

Run:  python src/prepare_data.py
"""

from __future__ import annotations

import json
import os
import random
import sys
import sysconfig
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data"

TARGET_VAL_BYTES = 400_000      # held-out Python code for evaluation
TARGET_POOL_BYTES = 2_000_000   # largest target pool we will ever draw from
SEED = 1234


def load_wikitext(split: str) -> bytes:
    import pandas as pd

    df = pd.read_parquet(RAW / f"wikitext2_{split}.parquet")
    text = "".join(df["text"].tolist())
    return text.encode("utf-8")


def python_files() -> list[Path]:
    """All pure-Python stdlib files, excluding tests and third-party packages."""
    stdlib = Path(sysconfig.get_paths()["stdlib"])
    skip = ("site-packages", "test", "tests", "idlelib", "lib2to3", "__pycache__",
            "turtledemo", "tkinter", "ensurepip")
    files = []
    for p in sorted(stdlib.rglob("*.py")):
        rel = p.relative_to(stdlib)
        if any(part in skip or part.startswith("test") for part in rel.parts):
            continue
        files.append(p)
    return files


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    # ---- generic: English ----
    g_train = load_wikitext("train")
    g_val = load_wikitext("validation")
    np.frombuffer(g_train, dtype=np.uint8).tofile(OUT / "generic_train.bin")
    np.frombuffer(g_val, dtype=np.uint8).tofile(OUT / "generic_val.bin")

    # ---- target: Python code, split by *file* so validation is unseen code ----
    files = python_files()
    rng = random.Random(SEED)
    rng.shuffle(files)
    stdlib = Path(sysconfig.get_paths()["stdlib"])

    val_parts, val_names, pool_parts = [], [], []
    val_len = pool_len = 0
    for p in files:
        b = p.read_bytes()
        if val_len < TARGET_VAL_BYTES:
            val_parts.append(b)
            val_names.append(str(p.relative_to(stdlib)))
            val_len += len(b)
        elif pool_len < TARGET_POOL_BYTES:
            pool_parts.append(b)
            pool_len += len(b)
        else:
            break
    t_val = b"\n".join(val_parts)
    t_pool = b"\n".join(pool_parts)[:TARGET_POOL_BYTES]
    np.frombuffer(t_val, dtype=np.uint8).tofile(OUT / "target_val.bin")
    np.frombuffer(t_pool, dtype=np.uint8).tofile(OUT / "target_train.bin")

    manifest = {
        "tokenizer": "utf-8 bytes (vocab 256)",
        "generic_source": "WikiText-2 raw v1 (Salesforce/wikitext on Hugging Face), CC BY-SA 3.0",
        "target_source": f"CPython {sys.version.split()[0]} standard library (.py files), PSF License",
        "generic_train_tokens": len(g_train),
        "generic_val_tokens": len(g_val),
        "target_pool_tokens": len(t_pool),
        "target_val_tokens": len(t_val),
        "target_val_files": val_names,
        "seed": SEED,
    }
    (OUT / "data_manifest.json").write_text(json.dumps(manifest, indent=2))
    for k, v in manifest.items():
        if k != "target_val_files":
            print(f"{k:>22}: {v}")


if __name__ == "__main__":
    main()

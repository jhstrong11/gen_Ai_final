# How Much Scarce Data Belongs in Every Batch? Testing a Mixture Scaling Law on Models We Trained Ourselves

**Jackson Strong & Michael Fudge** · DS 5690 Generative AI Models in Theory & Practice · Vanderbilt University · Fall 2026

| | |
|---|---|
| 🎥 **Video presentation** | _ADD ZOOM LINK HERE_ |
| 🧪 **Interactive demo** | [`demo/index.html`](demo/index.html) (open in any browser, works offline) |
| 📊 **All results** | [`results/`](results/) (raw checkpoints, fits, method comparison) |
| 📄 **Paper we build on** | Sedova, Seto, Schluter & Ablin (2026), *Scaling Laws for Mixture Pretraining Under Data Constraints*, arXiv:2605.12715 |
| 🗂 **Our earlier paper presentation** | [jhstrong11/Scaling-Laws-for-Mixture-Pretraining-Under-Data-Constraints](https://github.com/jhstrong11/Scaling-Laws-for-Mixture-Pretraining-Under-Data-Constraints) |

> **TL;DR.** <!--TLDR-->

---

## 1. Purpose

When a domain you care about is scarce (a low-resource language, math, or code), the standard approach is to *mix* it with abundant generic web text during pretraining. One knob controls the recipe: **h**, the share of each batch drawn from the scarce target set. Because the target set is small, h also fixes how often it repeats:

$$ r = \frac{h \cdot D_\text{total}}{D_\text{target}} $$

If h is too small, the model barely sees the target domain. If h is too large, the model memorises the repeated target set and stops improving.

For our SOTA paper presentation we studied Sedova et al. (2026). They propose a **repetition-aware scaling law** that predicts target-domain loss from (h, D_total, D_target) and use it to pick h. Their headline claim is that in a mixture, scarce data can be repeated **15–20 times** rather than the ~4 epochs recommended for single-source training. The paper releases no code and no fitted parameters, so our presentation had to *calibrate* the law to reproduce the paper's numbers. It never touched a real training run.

**This project closes that gap.** We train GPT-style models ourselves on English + Python-code mixtures, fit the laws to our own runs, and ask:

1. Does the repetition-aware law describe real loss curves better than a law that ignores repetition?
2. If we fit the law on short runs only, does it choose a good h for a longer run?
3. Is the law a better way to choose h than the simple rules practitioners actually use (the 4-epoch rule, 50/50 mixing, training on the target alone)?
4. Do the paper's qualitative findings hold at a much smaller scale: optimal repetition well above 4, growing with the budget?

### Background

| Work | Setting | What it says about repetition |
|---|---|---|
| Kaplan et al. 2020; Hoffmann et al. 2022 (Chinchilla) | one source, all data fresh | loss is a power law in parameters N and tokens D; no repetition |
| Muennighoff et al. 2023, *Scaling Data-Constrained LMs* | one source, everything repeats | repeated tokens lose value; up to ~4 epochs is almost as good as fresh data (the "4-epoch rule") |
| Ye et al. 2025; Shukor et al. 2025 (data-mixing laws) | many sources, all unlimited | predict loss from mixture weights, but treat repeated tokens as fresh |
| **Sedova et al. 2026** (this project) | one scarce source + one unlimited source | discount repeats with ρ(r); fresh generic data keeps effective data growing, so the optimum sits at r ≈ 15–20 |

The law (paper Eq. 5.1–5.3), with fitted parameters θ = (E, A, α, r₁, τ, γ):

$$ \rho(r) = r_1\left(1 - e^{-(r-1)/r_1}\right), \qquad D_\text{eff} = (1-h)\,D_\text{total} + \tau\, D_\text{target}\bigl(1 + \rho(r)\bigr) $$

$$ L(h, D_\text{total}, D_\text{target}) = E + \frac{A}{D_\text{eff}^{\alpha}} + \gamma h $$

The **repetition-agnostic** baseline drops the discount and counts every target token as fresh: D_eff = (1−h)·D_total + τ·h·D_total.

## 2. Methods

### Data (two sources)

| Role | Source | Size | License |
|---|---|---|---|
| Generic, "unlimited" | WikiText-2 raw (English Wikipedia), [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext) | 10.9M training tokens; **never repeated** in any run | CC BY-SA 3.0 |
| Target, scarce | Python source code from the CPython 3.11 standard library | pools of **100K** and **400K** tokens | PSF License |
| Evaluation | 400K tokens of held-out Python *files* (disjoint from the pool) + 1.1M tokens of WikiText-2 validation | | |

Tokens are UTF-8 bytes (vocabulary of 256). With a byte vocabulary there is no 50K-row embedding table, so the models are small enough to train on a laptop CPU and nothing has to be downloaded for tokenisation. Python is a deliberately *different* domain from English, so mixing effects show up clearly even in tiny models. The target is validated on *unseen* files, so loss on it measures generalisation, not memorisation.

### Model (course connection: the transformer)

A GPT-2-style decoder-only transformer ([`src/model.py`](src/model.py)), the same architecture family as the paper and the course's transformer walkthrough: learned positional embeddings, pre-LayerNorm blocks with **masked multi-head self-attention** and a 4× GELU MLP, tied input/output embeddings, and **next-token cross-entropy**. Context is 128 tokens.

| Size | d_model | layers | heads | non-embedding params |
|---|---|---|---|---|
| S | 96 | 3 | 4 | 0.34M |
| M | 160 | 4 | 4 | 1.24M |

### Training (course connection: pretraining recipe and data mixing)

[`src/train.py`](src/train.py) uses AdamW (β = 0.9/0.95, weight decay 0.1), learning rate 2e-3 with 100 warm-up steps and then a **constant** rate, as in the paper, batches of 32 × 128 tokens, and gradient clipping at 1.0.

The mixing lives entirely in the data loader, exactly as in the paper. Each sequence comes from the target pool with probability h, otherwise from the generic stream.
- **Generic** text is read sequentially from a random start, so it never repeats.
- **Target** windows are visited in a fresh random order each epoch, so after D tokens the pool has been seen exactly r = h·D/D_target times ([verified by a unit test](tests/test_core.py)).

Because the learning rate is constant, the checkpoint at 0.5M, 1M, 2M or 4M tokens of an 8M-token run is a fair stand-in for a shorter run. So each run gives the loss at five budgets.

### Experimental grid ([`src/sweep.py`](src/sweep.py))

- **Model size:** S, M
- **Target pool D_target:** 100K, 400K tokens
- **Target share h:** 0, 1%, 2%, 5%, 10%, 20%, 35%, 50%, 75%, 100%
- **Budgets D_total:** 0.5M, 1M, 2M, 4M, 8M tokens

That is 40 runs and 200 checkpoints, plus 9 replicate runs (3 extra seeds at h = 5%, 20%, 50% for S/100K) to measure seed noise. The whole sweep runs on an 8-core Intel laptop CPU in about 3 hours.

### Conditions compared: five ways to choose h

| # | Method | How h is chosen for an 8M-token run |
|---|---|---|
| 1 | **Repetition-aware law** (Sedova et al.) | fit L on runs ≤ 4M tokens, take argmin_h at 8M |
| 2 | **Repetition-agnostic law** (Shukor et al.–style) | same fitting and selection, but no ρ(r) discount |
| 3 | **4-epoch rule** (Muennighoff et al.) | largest h with r ≤ 4 |
| 4 | **50/50 mixing** | h = 0.5, a common default |
| 5 | **Target only** | h = 1, no mixing |

Both laws are fitted exactly as in the paper (Eq. 5.4): a weighted Huber loss (δ = 10⁻³) with weights max(r·h, 0.01), minimised by basin-hopping with L-BFGS-B ([`src/analyze.py`](src/analyze.py)). Each (model size, pool) setting gets its own 6-parameter L_fix.

## 3. Evaluation

The question is which method would have been the best guide *before* running the long experiment. So every method sees only runs of ≤ 4M tokens and is scored on the **held-out 8M-token checkpoints**, which no fit ever sees.

| Metric | What it measures |
|---|---|
| **wR², fit and held-out** | how well each law describes the loss surface (paper Table 1); weights as in the fit |
| **Excess loss** | measured loss at the method's chosen h minus the best loss available at 8M tokens (measured surface, interpolated in log h) |
| **Wasted compute** (paper Table 2) | share of the 8M-token budget the best h would *not* have needed to reach the loss the method got |
| **r\* vs budget** | does the measured optimal repetition exceed 4 and grow with the budget, as the paper claims? |
| **English loss** | what mixing costs on the generic domain (the trade-off the target-only optimisation ignores) |
| **Seed noise** | standard deviation across 4 seeds: the smallest difference we can trust |

<!--RESULTS-->

## Reproducing everything

```bash
conda create -p .venv python=3.11 -y          # PyTorch 2.2.2 is the last release with Intel-Mac wheels
.venv/bin/pip install -r requirements.txt
mkdir -p data/raw && cd data/raw              # WikiText-2 raw (~7 MB)
for s in train validation test; do curl -sSLo wikitext2_$s.parquet \
  https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/$s-00000-of-00001.parquet; done
cd ../..
.venv/bin/python src/prepare_data.py          # builds data/*.bin
.venv/bin/python src/sweep.py --workers 6 --threads 2   # ~3 h on an 8-core laptop CPU; resumable
.venv/bin/python src/analyze.py               # tables, figures, demo/data.js
.venv/bin/python -m pytest tests -q
open demo/index.html
```

A single run: `python src/train.py --size S --h 0.2 --d_target 100000 --budgets 1e6,4e6`. On a GPU, larger sizes can be added to `MODEL_SIZES` in `src/model.py`.

## Repository layout

```
src/prepare_data.py   build byte-level English + Python datasets
src/model.py          GPT-2-style decoder (S, M sizes)
src/train.py          mixture sampler + constant-LR training, logs loss at each budget
src/sweep.py          the experimental grid, run in parallel CPU processes
src/scaling_law.py    the law, baselines, fitting, metrics (from our presentation repo)
src/analyze.py        law fits, method comparison, figures, demo data
tests/test_core.py    sampler repetition count, model, law sanity checks
results/runs/         one JSONL per run (all checkpoints)
results/*.csv|json    fits, method comparison, seed noise, summary
figures/              every figure in this README
demo/                 interactive Mixture Planner fitted on our runs
docs/video_outline.md outline for the recorded presentation
```

## Team contributions

> _Jackson and Michael: edit this table so it states exactly who did what before submitting._

| Area | Owner | Files |
|---|---|---|
| Data pipeline (English + Python sources, byte tokenisation, held-out file split) | Jackson | `src/prepare_data.py` |
| Model, mixture sampler, training loop, sweep runner | Jackson | `src/model.py`, `src/train.py`, `src/sweep.py`, `tests/` |
| Scaling-law implementation and fitting (carried over from our presentation) | Jackson & Michael | `src/scaling_law.py` |
| Baselines, evaluation metrics, method comparison, figures | Michael | `src/analyze.py`, `figures/`, `results/` |
| Interactive demo | Michael | `demo/` |
| Write-up and video | both | `README.md`, `docs/video_outline.md` |

Development was assisted by Claude (Anthropic), an AI coding assistant. All experimental design choices, results and interpretations were reviewed by the team.

## References

- Sedova, A., Seto, S., Schluter, N., & Ablin, P. (2026). *Scaling Laws for Mixture Pretraining Under Data Constraints*. arXiv:2605.12715.
- Muennighoff, N., et al. (2023). *Scaling Data-Constrained Language Models*. NeurIPS.
- Hoffmann, J., et al. (2022). *Training Compute-Optimal Large Language Models* (Chinchilla). NeurIPS.
- Kaplan, J., et al. (2020). *Scaling Laws for Neural Language Models*. arXiv:2001.08361.
- Shukor, M., et al. (2025). *Scaling Laws for Optimal Data Mixtures*. arXiv.
- Ye, J., et al. (2025). *Data Mixing Laws: Optimizing Data Mixtures by Predicting Language Modeling Performance*. ICLR.
- Radford, A., et al. (2019). *Language Models are Unsupervised Multitask Learners* (GPT-2).
- Vaswani, A., et al. (2017). *Attention Is All You Need*. NeurIPS.
- Merity, S., et al. (2016). *Pointer Sentinel Mixture Models* (WikiText). arXiv:1609.07843.

## Licenses

Code: MIT (see [LICENSE](LICENSE)). WikiText-2: CC BY-SA 3.0. CPython standard library source: PSF License Agreement. Neither dataset is redistributed here; `src/prepare_data.py` rebuilds both.

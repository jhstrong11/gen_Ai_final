# How Much Scarce Data Belongs in Every Batch? Testing a Mixture Scaling Law on Models We Trained Ourselves

**Jackson Strong & Michael Fudge** · DS 5690 Generative AI Models in Theory & Practice · Vanderbilt University · Fall 2026

| | |
|---|---|
| 🎥 **Video presentation** | [Watch the recording (12 min)](https://github.com/jhstrong11/gen_Ai_final/blob/main/video_presentation.mp4) · file: [`video_presentation.mp4`](video_presentation.mp4) |
| 🧪 **Interactive demo** | [`demo/index.html`](demo/index.html) (open in any browser, works offline) |
| 📊 **All results** | [`results/`](results/) (raw checkpoints, fits, method comparison) |
| 📄 **Paper we build on** | Sedova, Seto, Schluter & Ablin (2026), *Scaling Laws for Mixture Pretraining Under Data Constraints*, arXiv:2605.12715 |
| 🗂 **Our earlier paper presentation** | [jhstrong11/Scaling-Laws-for-Mixture-Pretraining-Under-Data-Constraints](https://github.com/jhstrong11/Scaling-Laws-for-Mixture-Pretraining-Under-Data-Constraints) |

> **TL;DR.** We trained 49 small GPT-style models from scratch on mixtures of English and scarce Python code (200 checkpoints). Three of the paper's claims hold at this tiny scale. (1) The best mixture repeats the scarce data **10–16 times**, far beyond the 4-epoch rule. (2) The best repetition count **grows with the training budget**. (3) Ignoring repetition is a bad guide. However, the paper's law **cannot model severe overfitting**, where loss *rises* with more training at a fixed mixture. With a 100K-token pool, that failure makes it recommend h ≈ 1% when the best is ≈ 20%. Adding one term, η·h·ln r, fixes this. Fit only on runs of ≤ 4M tokens, our **overfit-aware law** chose the 8M-token mixture best of six methods: mean excess loss **0.036** vs **0.21–0.29** for the alternatives.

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

**Our extension, the overfit-aware law,** adds one term:

$$ L_\text{ours} = E + \frac{A}{D_\text{eff}^{\alpha}} + \gamma h + \eta\, h \ln r $$

In the original law, effective data only grows as training continues, so at a fixed h the predicted loss can only fall or plateau. We flagged this on slide 13 of our paper presentation as a property we suspected would matter. The new term grows with the number of passes r, weighted by the share h of the batch that is being memorised. That lets predicted loss turn upward once a small pool has been repeated too often. It adds one parameter (η ≥ 0) and reduces to the paper's law when η = 0.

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

That is 40 runs, plus 9 replicate runs (3 extra seeds at h = 5%, 20%, 50% for S/100K) to measure seed noise: 49 runs and 245 checkpoints. The whole sweep took about 2.5 hours of compute on an 8-core Intel laptop CPU (6 runs in parallel, 2 threads each).

### Conditions compared: six ways to choose h

| # | Method | How h is chosen for an 8M-token run |
|---|---|---|
| 1 | **Overfit-aware law** (ours) | fit L_ours on runs ≤ 4M tokens, take argmin_h at 8M |
| 2 | **Repetition-aware law** (Sedova et al.) | same fitting and selection with the paper's L_fix |
| 3 | **Repetition-agnostic law** (Shukor et al.–style) | same, but no ρ(r) discount |
| 4 | **4-epoch rule** (Muennighoff et al.) | largest h with r ≤ 4 |
| 5 | **50/50 mixing** | h = 0.5, a common default |
| 6 | **Target only** | h = 1, no mixing |

All three laws are fitted exactly as in the paper (Eq. 5.4): a weighted Huber loss (δ = 10⁻³) with weights max(r·h, 0.01), minimised by basin-hopping (60 hops) with L-BFGS-B ([`src/analyze.py`](src/analyze.py)). Each (model size, pool) setting gets its own fit: 6 parameters, or 7 for ours. As in the paper (Section 5), the laws are fitted and searched only where r ≥ 1, i.e. where the target set has been seen at least once. This drops the h = 0 runs and the low-h, short-budget checkpoints. We found it is necessary: the English-only model never learns Python (loss ≈ 5.3), and a law in which generic tokens count toward D_eff cannot represent that.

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

## 4. Results

All numbers below come from [`results/`](results/) and are regenerated by `python src/analyze.py`. Loss is cross-entropy on held-out Python files, in nats per byte.

### 4.1 The measured optimum: 10–16 repetitions, growing with the budget

![Optimal repetition vs budget](figures/optimal_r_vs_budget.png)

| Setting (model / pool) | Best h at 8M tokens | Repetitions r\* | Loss at best h | Loss, target only (h = 1) | Loss at 4-epoch h |
|---|---|---|---|---|---|
| S / 100K | 20% | **16** | 2.53 | 5.07 | 2.82 |
| S / 400K | 75% | **15** | 1.77 | 1.87 | 2.08 |
| M / 100K | 20% | **16** | 2.45 | 5.25 | 2.57 |
| M / 400K | 50% | **10** | 1.72 | 1.98 | 1.82 |

- **Optimal repetition is far above 4 in every setting.** It is 10–16 at 8M tokens, the same range as the paper's 15–20, even though our models are about 80–2,400× smaller and our domain pair is English → Python rather than English → German.
- **It grows with the budget** (figure above). For M/100K it goes from 5 at 0.5M tokens to 7.5, 10, 14 and 16 at 8M. At the shortest budgets with the 400K pool, the best choice is simply h = 100% (the straight segments), because the pool has not yet been repeated enough to hurt.
- **Over-repetition is catastrophic at this scale.** With a 100K pool, training on Python alone for 8M tokens (r = 80) ends *worse* than having seen no Python at all (5.25 vs 5.26 for M). The model memorises the 100K tokens and stops generalising to unseen files.
- **A bigger model wants fewer repeats, where it shows.** With the 400K pool the larger M model peaks at r\* = 10 versus 15 for S. This matches the paper's "bigger models overfit sooner", but our h grid is too coarse to call it more than suggestive. With the 100K pool both sizes peak at 16.

### 4.2 Choosing h for a longer run from short runs

![Method comparison](figures/method_comparison.png)

| Method | Mean excess loss (4 settings) | Worst excess loss | Median compute wasted |
|---|---|---|---|
| **Overfit-aware law (ours)** | **0.036** | **0.10** | **27%** |
| 4-epoch rule | 0.206 | 0.31 | 68% |
| 50/50 mixing | 0.221 | 0.69 | 47% |
| Repetition-aware law (paper) | 0.272 | 0.56 | 75% |
| Repetition-agnostic law | 0.293 | 0.56 | 75% |
| Target only | 1.426 | 2.81 | 87% |

h chosen at 8M tokens ([`results/method_comparison.csv`](results/method_comparison.csv)):

| Setting | measured best | ours | paper's law | agnostic | 4-epoch | 50/50 |
|---|---|---|---|---|---|---|
| S / 100K | 20% | **25%** | 1.2% | 1.2% | 5% | 50% |
| S / 400K | 75% | 100% | 100% | 100% | 20% | 50% |
| M / 100K | 20% | **18.7%** | 1.2% | 1.2% | 5% | 50% |
| M / 400K | 50% | **47%** | **48.5%** | 80% | 20% | **50%** |

- With the **large pool and the larger model (M/400K)**, where overfitting is mild, the paper's law works as advertised: it chooses 48.5% (best measured 50%, excess loss 0.004). The repetition-agnostic law overshoots to 80% because it counts every repeat as fresh data, which is the paper's central argument against it.
- With the **small 100K pool**, the paper's law fails. It recommends h ≈ 1.2%, the lowest h its valid range allows, and loses 0.43–0.56 nats/byte. Our extension chooses 18.7% and 25% against measured optima of about 20%.
- On **S/400K** every law extrapolates to h = 100%: in the ≤ 4M-token runs, target-only was still the best. The upturn only appears at 8M tokens (r = 20), which none of the fitted runs reached (max r = 10 there). None of the laws predicted it.
- **Compute wasted** (the paper's Table 2 metric) is harsh at our scale. On S/100K our choice is only 0.028 worse than the best, roughly one seed standard deviation, yet that loss was already reachable with 4M tokens, so it scores as 51% "wasted". We report excess loss as the primary metric for this reason.

### 4.3 How well each law fits

![Predicted vs measured](figures/pred_vs_measured.png)

| Setting | Law | wR², fit points | MAE on held-out 8M checkpoints |
|---|---|---|---|
| S / 100K | paper / agnostic / **ours** | −0.14 / 0.11 / **0.89** | 0.50 / 0.50 / **0.26** |
| M / 100K | paper / agnostic / **ours** | 0.30 / 0.30 / **0.91** | 0.58 / 0.58 / **0.34** |
| S / 400K | paper / agnostic / ours | 0.99 / 0.99 / 0.99 | **0.06** / 0.09 / 0.09 |
| M / 400K | paper / agnostic / ours | 0.98 / 0.96 / 0.98 | **0.05** / 0.12 / 0.06 |

With the large pool, all laws fit well (wR² ≈ 0.98), and the paper's law extrapolates the loss *level* best. With the small pool, the original law cannot fit the overfitting runs at all. Ours captures their shape (wR² 0.89–0.91), but it still under-predicts the 8M-token losses by about 0.3: it gets the *location* of the optimum right more reliably than its *depth*. Full parameters are in [`results/law_fits.csv`](results/law_fits.csv). Measured curves against our law's predictions for every budget:

![Loss vs h, overfit-aware law](figures/loss_vs_h_overfit_aware.png)

and against the paper's law ([`figures/loss_vs_h_rep_aware.png`](figures/loss_vs_h_rep_aware.png)).

### 4.4 What mixing costs on English

![English vs Python loss](figures/tradeoff_english_vs_python.png)

English validation loss stays within about 0.2 nats/byte (1.8–2.2) for every h up to 75% and only jumps at h = 100%, when the model sees no English at all. At this scale, adding up to 75% code is essentially free on the generic domain. The paper reports a steadier decline in English accuracy as h rises, which a larger-capacity model with more to forget would more plausibly show.

### 4.5 Noise

Four seeds of S/100K at h ∈ {5%, 20%, 50%} give a median standard deviation of **0.034** nats/byte, with a maximum of 0.17 at the very first 0.5M-token checkpoint ([`results/seed_noise.csv`](results/seed_noise.csv)). Differences below about 0.05 in this README should be read as ties.

### 4.6 Demo

[`demo/index.html`](demo/index.html) is an interactive version of the planner from our presentation, rebuilt on our fitted parameters. Download the repo and open the file directly; it needs no server and no internet. Pick a setting and budget to see all three laws next to the measured runs. Drag a slider to set your own h. Then use "Predict, then check" to compare your guess, the paper's law and ours with what training actually produced. Budgets of 16M and 32M tokens show the laws' extrapolations.

## 5. Discussion

**Why the paper's main claims reproduce.** The mechanism the paper identifies needs no scale to work. Generic tokens are never repeated, so even when repeated Python stops adding value, every step still brings fresh English that keeps the model learning general sequence structure. Mixing therefore delays the point at which repetition hurts, and a longer budget pushes the optimum to more repeats. We see both effects plainly with 0.3M–1.2M-parameter byte-level models.

**Why the paper's law fails on small pools.** The law's only way to say "too much target data" is through D_eff saturating plus the linear γh cost. At a fixed h, D_eff still increases with D_total, so predicted loss can never *rise* with more training. Our 100K-token runs show exactly that rise: at h = 100% the M model goes from 2.72 to 4.30 to 5.25 as training continues. The weighted fit (weights ∝ r·h) gives those high-repetition points the most weight, so the optimiser turns γ up to penalise every large h. The law then recommends almost no target data. The paper's models are about 80–2,400× larger, but their target pools (10M–1B tokens) are also far bigger relative to the repetitions they test. It is plausible that their runs rarely reach this regime, and our results suggest the law should not be trusted when they do.

**Why the fix works, and its limits.** An η·h·ln r term is the simplest addition that lets loss turn upward with repetition, and one parameter was enough to move the chosen h from 1% to about 20% in both small-pool settings. But we did not derive the functional form from first principles; it is a fitted correction. Its loss-level predictions are still about 0.3 off on small pools, and it did not anticipate the S/400K upturn that was absent from its training range. No method can extrapolate an overfitting onset that the fitted runs never reached. "Fit small, check big" still means *check*.

**What these results establish.** At small scale and for one domain pair (English → Python), with constant learning rates:
- optimal repetition in a mixture is well above 4 and grows with the budget;
- the repetition-agnostic law overestimates how much scarce data to use;
- when severe overfitting is present, the paper's law can give badly wrong advice, and a single overfitting term repairs it.

**What they do not establish.** Anything about billion-parameter models. Whether ln r is the right form. Whether the results transfer to other domain pairs or tokenisers. Whether they survive cosine learning-rate schedules, whose decay changes how memorisation shows up. Our comparison rests on four settings and one seed for most runs, so its ranking is suggestive rather than statistically tested.

## 6. Conclusions

**Limitations.**
- **Scale:** 0.34M–1.24M-parameter byte-level models trained on a laptop CPU for at most 8M tokens. The paper's models are about 80–2,400× larger and train on roughly 1,000–7,000× more tokens.
- **Data:** WikiText-2 limits the "unlimited" generic stream to 10.9M tokens. It never repeated in any run, but it caps the budgets we could test.
- **Statistics:** one seed per grid point except the replicate set; a 10-value h grid; the fit and evaluation budgets differ by only 2×.
- **Schedule:** constant learning rate only, so intermediate checkpoints stand in for shorter runs, as in the paper's own design.

**Next steps.**
1. Repeat the grid on a GPU at 10–100M parameters, with sub-word tokenisation, to see whether the small-pool failure persists.
2. Test the overfit-aware term with a held-out *model size*, using the size-dependent L_size.
3. Answer our presentation's class question: make the generic source finite too (two repeating sources) and give it its own ρ.
4. Compare constant and cosine learning-rate schedules.

**Connections to the course.**
- **Transformers:** a GPT-2-style decoder with masked self-attention and next-token loss.
- **Pretraining and data:** mixture sampling, data repetition and memorisation versus generalisation, measured on held-out files.
- **Scaling laws:** Chinchilla-style power laws in effective data, fitted with the paper's robust procedure.
- **Evaluation:** held-out extrapolation, baselines, seed noise, and the paper's compute-waste metric.

The project turns the paper we presented into an experiment we can rerun from scratch on a laptop: `python src/sweep.py && python src/analyze.py`.

## Reproducing everything

```bash
conda create -p .venv python=3.11 -y          # PyTorch 2.2.2 is the last release with Intel-Mac wheels
.venv/bin/pip install -r requirements.txt
mkdir -p data/raw && cd data/raw              # WikiText-2 raw (~7 MB)
for s in train validation test; do curl -sSLo wikitext2_$s.parquet \
  https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/$s-00000-of-00001.parquet; done
cd ../..
.venv/bin/python src/prepare_data.py          # builds data/*.bin
.venv/bin/python src/sweep.py --workers 6 --threads 2   # ~2.5 h on an 8-core laptop CPU; resumable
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
src/analyze.py        three law fits (incl. our overfit-aware law), six-way method comparison, figures, demo data
tests/test_core.py    sampler repetition count, model, law sanity checks
results/runs/         one JSONL per run (all checkpoints)
results/*.csv|json    fits, method comparison, seed noise, summary
figures/              every figure in this README
demo/                 interactive Mixture Planner fitted on our runs
docs/video_outline.md outline for the recorded presentation
docs/video_script.pdf full spoken script for the video
video_presentation.mp4 the recorded Zoom presentation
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

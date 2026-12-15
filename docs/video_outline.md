# Video outline (target 12–14 minutes, both speakers about equally)

Record over Zoom with both cameras on, sharing the README, figures and `demo/index.html`.

| Time | Section | Speaker | What to show / say |
|---|---|---|---|
| 0:00–0:40 | Hook | Jackson | One knob h; scarce Python code mixed into English. Last time we *presented* a law calibrated to the paper; this time we trained the models. |
| 0:40–2:30 | 1. Purpose + background | Jackson | r = h·D/D_target. Chinchilla → Muennighoff 4-epoch rule → mixing laws → Sedova et al. (the background table). The four questions we test. |
| 2:30–5:00 | 2. Methods | Jackson | Data table (WikiText-2 + CPython stdlib, held-out *files*), GPT-2-style decoder, sampler in the loader, constant LR → checkpoints = budgets. Grid: 2 sizes × 2 pools × 10 h × 5 budgets. |
| 5:00–6:30 | 3. Evaluation | Michael | Six conditions, including our overfit-aware law (one extra term, η·h·ln r). Fit on ≤ 4M tokens, score at 8M (held out). Metrics: wR², excess loss, wasted compute, r* vs budget, seed noise. |
| 6:30–9:30 | 4. Results + demo | Michael | Headline: optimum at 10–16 repeats (`optimal_r_vs_budget.png`); the paper's law picks ~1% on the 100K pool, ours ~20% (`method_comparison.png`, `loss_vs_h_overfit_aware.png`); English cost is flat to 75% (`tradeoff_english_vs_python.png`). Demo: "predict then check" at 8M tokens; switch settings; drag the budget to 32M to show extrapolation. |
| 9:30–11:30 | 5. Discussion | both | Fresh generic data keeps the model learning, so mixtures tolerate repeats. The paper's law cannot model loss rising at fixed h (our slide-13 critique, now measured). Our term fixes the choice but not the loss level; nobody predicted the S/400K upturn. What this does and does not establish. |
| 11:30–13:30 | 6. Limitations, next steps, course links | Jackson → Michael | Tiny models / bytes / CPU; one seed for most runs; next: GPU scale, two finite sources (our slide-14 question), cosine LR. Course links: transformer, pretraining, scaling laws, data mixing. |
| 13:30–14:00 | Close | both | Takeaways + repo link. |

Checklist: the video link is in the README, the demo is run on screen, and both people speak.

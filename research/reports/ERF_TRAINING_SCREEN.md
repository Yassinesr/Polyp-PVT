# Training-time persistent error recovery screen
Exploratory, single seed, not a novelty claim. Date 2026-12-11.
Previous recovery experiments: prediction selection, selective abstention, frozen-feature probes and region utility failed the primary gates; directional probability/RGB pixel correction gave +.299/+ .324 pp but below .50 pp. Avoid further post-hoc threshold tuning.
Related work: region-specific adaptive error penalties (https://pmc.ncbi.nlm.nih.gov/articles/PMC11346301/); false-positive/false-negative distractions in polyp segmentation RA-DENet (https://www.sciencedirect.com/science/article/pii/S0010482523001695). Neither establishes that our selection rule is novel. Hard-pixel mining is established; isolate cross-orientation persistence from ordinary hard mining.
Arms: existing A6 I/H/V mean supervision; hard = A6 + independently selected class-wise hard pixels per view; persistent = A6 + same class budgets selected by minimum aligned signed error margin over all three views. A positive minimum implies shared raw-logit error, not necessarily normalized-map error. If too few shared errors, selection fills the fixed quota with next ranked pixels, so this is persistent-prioritized, not exclusively shared. Detached scoring, full candidate batch replay with restored RNG and BN buffers, one graph resident at a time. All four foreground/background structure loss pairs retained, auxiliary BCE on summed foreground logits, soft target preserved. Fixed weight .25, three warmup epochs (smoke activates immediately), each class top 10% capped at 2% of image pixels. Same additional scoring passes and updates in both new arms; no inference modules. A6 has fewer forward passes, so hard is the matched-compute control. Selection targets raw signed logit margins whereas validation normalizes maps.
Data: same 1288/162 source train/validation manifest as A6. Reused validation is exploratory, no untouched claims. No benchmark evaluation or data access. Select best checkpoint by validation Dice. Same seed, optimizer and multiscale schedule, 29 epochs. Record upright and worst-view hard Dice, FN/FP and shared error fractions from frozen best checkpoints. Screen: persistent must exceed both A6 and hard by .005 upright validation Dice and not increase shared FN rate relative to A6; descriptive not significance. No retuning on this validation. If successful, independent confirmation and paired seeds needed. No architecture or novelty claim from screen alone.
Implementation: lib/erf_training.py, Train_noaug.py --erf_mode, run_erf_train.sh. Unit and GPU smoke tests run by launcher; remote environment not tested by author.

## Outcome (2026-12-11)
Researcher-supplied completed diagnostic summary, 162 reused source-validation images, best-validation checkpoints; SHA256 prefixes A6 8ed874497228, hard 14d93d3b2386, persistent 79afc26d7f0f. Hard Dice at .5 after per-image normalization, not benchmark threshold-sweep mDice. Rounded percentages:
| Metric | A6 | Hard | Persistent |
|---|---:|---:|---:|
| Upright Dice | 91.74 | 91.65 | 91.67 |
| Worst orientation Dice | 90.04 | 89.47 | 89.07 |
| Mean fusion Dice | 91.49 | 91.75 | 91.56 |
| Shared FN (mean image-wise FG fraction) | 4.06 | 6.02 | 5.26 |
| Recoverable FN | 1.97 | 1.94 | 1.63 |
| Shared error fraction (pooled) | 74.63 | 72.20 | 75.54 |
| Oracle gain (pp) | 2.31 | 2.21 | 2.17 |
| Small (n=10) upright Dice | 79.14 | 79.46 | 76.60 |
| Low contrast (n=24) upright Dice | 90.61 | 90.81 | 89.42 |
| Larger (n=152) upright Dice | 92.57 | 92.45 | 92.66 |
Gate FAIL: persistent -0.07pp vs A6 and +0.02pp vs hard; shared FN +1.20pp vs A6. Total FN approximately 6.03/7.96/6.89%. Reduced oracle gap is not evidence of improved correctness. Hard mining reduces detail-degradation losses at tested severities; persistent does not show a consistent advantage. Small subgroup differences unreliable. Single seed and reused validation; no general causal or statistical claims.
Decision: stop these mining arms; no more tuning on this validation. Raw-logit selection vs normalized hard evaluation and quota fill on correct pixels are limitations, not demonstrated causes. Do not claim all error-aware learning is ruled out. Before another training run, audit selection composition, error geometry and mechanisms using already available train-only evidence, and define a distinct testable hypothesis with independent development/confirmation protocol. No benchmark results produced or GPU runs performed by assistant.

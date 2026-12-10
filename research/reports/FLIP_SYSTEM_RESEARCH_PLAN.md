# Evidence-led flip-based segmentation system — discovery protocol
Date: 2026-12-10
Status: exploratory, not a validated method or novelty claim.

## Facts and constraints

The six-seed FCT studies support flips, not an independent consistency gain (research/state.md).
The corrected ELOC seed-1 results supplied by the researcher are:

| Dataset | Baseline | A3 mean diagonal | A4 max flips | A5 max diagonal |
|---|---:|---:|---:|---:|
| CVC-300 | .861376 | .827275 | .862727 | .832250 |
| ClinicDB | .898533 | .910210 | .903628 | .908819 |
| Kvasir | .890583 | .901503 | .905947 | .897406 |
| ColonDB | .673359 | .656097 | .685118 | .666668 |
| ETIS | .651151 | .615712 | .638025 | .613419 |
| mean | .795000 | .782159 | .799089 | .783712 |

These are user-supplied scores, not independently reproduced here. A4 improves mean Dice by .00409 but does not beat the baseline on ETIS; A5 fails. A3/A5 compare aggregation for the same subset; A4/A5 compare transformation sets for max. Do not infer a general D4 effect or statistical significance from one seed.
A6 mean conventional flips is the missing matched control.
Previous diagnostic synthesis contained material errors; follow the audit addendum at af255f09, not the superseded claims of near-zero structural recovery or gradients from untrained models.
CLM-12 reports evidence that local polyp shading provides shape information; do not suppress it as a presumed shortcut.

## Literature evidence (author-reported; not directly comparable across protocols)
- Randomized Global Illumination Augmentation, 2024: https://pubmed.ncbi.nlm.nih.gov/38376971/
- ASPS, MICCAI 2024: https://papers.miccai.org/miccai-2024/083-Paper4128.html
- LSSNet, MICCAI 2024: https://papers.miccai.org/miccai-2024/482-Paper1926.html
- ESPNet, MICCAI 2025: https://papers.miccai.org/miccai-2025/0307-Paper4428.html
- CD-PolypNet, MICCAI 2025: https://papers.miccai.org/miccai-2025/0139-Paper2291.html
- KAN-AINet, MICCAI 2026: https://papers.miccai.org/miccai-2026/0524-Paper5427.html

Acquisition appearance and structural detail are supported research targets, not yet verified causes in our trained models. The literature does not establish that a combination of modules is novel or effective.

## Phase 1: no retraining except missing control
Run probe_flip_robustness.py on existing baseline, A4 and (once trained) A6 checkpoints. It hashes the checkpoint and confirms the original validation manifest, performs inference only on the 162 source-validation images, and records every image/condition result. Source validation was used for checkpoint selection; the probe is exploratory, not independent confirmation. The five familiar benchmarks have already been inspected and cannot be treated as untouched confirmatory sets for subsequent adaptive design.

Cross identity/H/V with clean, gamma .8/1.25, RGB gain 1.1/1/.9, smooth spatial gain .85--1.15, detail degradation .75/.50, and native 512 input vs 352. These fixed perturbations are diagnostic interventions, not a calibrated simulation of clinical sites. Report normalized hard Dice at .5 (not benchmark mDice), raw sigmoid hard Dice, worst/best orientation, mean fusion, pixel oracle, exact disjoint shared/recoverable FN/FP, and subgroup counts using fixed area <=2% and local contrast <=.05. Do not choose a severity after inspecting results. Native 512 changes receptive field and resolution together; it is not proof that detail alone causes improvement.
A6 trains with the exact conventional flip candidates and mean aggregation; run_eloc.sh A6 stops after validation checkpoint selection, no benchmark prediction.

## Phase 2: discriminate system mechanisms

1. If most relevant errors are shared across all three views, a prediction-consistency or selector-only system cannot repair them using those masks alone. If higher native resolution improves small/low-contrast cases, prioritize global context plus a high-resolution residual detail pathway. Test resolution-only and parameter-matched controls before claiming a new mechanism.
2. If modest acquisition perturbations substantially degrade predictions and produce shared errors, test appearance robustness with bounded, shape-preserving interventions and a controlled feature adapter. Verify the shading cue remains usable; compare a plain photometric augmentation arm.
3. If there is a substantial oracle gap but averaging recovers little, test learnability before training a large fusion architecture. Use out-of-fold source-training predictions and aligned intermediate features to learn an error/reliability predictor. Never use ground truth to route views at inference. Compare ordinary averaging and single-view models, assess on independent source groups; only then consider learned feature fusion.
4. If the evidence does not support a branch, do not implement it. No generic stack of attention, edge, Fourier, uncertainty, and consistency modules.

A candidate architecture is a flip-trained shared global encoder with a conditional local-detail residual decoder and/or view-aligned feature fusion, selected by the above probes. A shape-preserving appearance branch is conditional, not assumed. A new mechanism must outperform conventional supervised flips under matched updates and report parameter/FLOP/latency costs, with single-view or TTA inference controls as appropriate.

## Confirmation plan
Separate discovery from confirmatory data. Before adaptive architecture training, create grouped source-development and untouched confirmation splits where patient/video IDs permit (record provenance and duplicate checks); preserve a locked external dataset for final confirmation only with researcher approval. Do not select checkpoints or tune losses on the five familiar benchmark sets. Screen a single seed on source development, then paired six-seed replication across PraNet-V2 and Polyp-PVT if justified; include simple flip and compute-matched controls, effect sizes and uncertainty. No claim of novelty until a targeted closest-work search on the actual selected mechanism.

Implementation: probe_flip_robustness.py, summarize_flip_probe.py, A6 CLI. Static review only; local runtime unverified. No new architecture implemented yet; this is deliberate to avoid another speculative mechanism.

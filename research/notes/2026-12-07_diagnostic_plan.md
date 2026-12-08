# FCT Mechanistic Diagnosis — Phase 0-2 Report

**Date:** 2026-12-07  
**Status:** Audit complete, blockers identified, literature investigation and pre-registration in progress

---

## Executive Summary

**Current situation:** FCT beats vanilla on both networks under test-set oracle selection, but consistency adds nothing measurable beyond ordinary flip augmentation. Plain flips account for 76-86% of FCT's unseen-hospital gain. No pre-registered test shows FCT beating plain flip augmentation.

**Checkpoint selection blocker:** All existing checkpoints were selected using the five-set test mean (oracle rule, DEC-15). No independent validation split or validation-selected checkpoints exist. The checkpoint selection policy requires validation-based selection before diagnostics, but this blocks all proposed measurements.

**Recommendation:** Proceed with training-data diagnostics using fixed last checkpoints for exploratory analysis, clearly labeled as non-validation measurements. Document this limitation. Carve validation split from training data for future work if owner approves.

---

## Phase 0: Repository Audit

### Available Checkpoints

**Primary diagnostic population (plain flip augmentation):**
- `PVT_FLIP1_s1` through `PVT_FLIP1_s6` — Polyp-PVT, 100 epochs, 99 evaluations
- `PRANETV2_FLIP1_s1` through `PRANETV2_FLIP1_s6` — PraNet-V2, 30 epochs, 29 evaluations

**Reference arms (all test-oracle selected):**
- Vanilla: `PVT_VANILLA_s1-6`, `PRANETV2_VANILLA_s1-6`
- Three supervised views: `S3_s1-6` (PVT), `PRANETV2_S3_s1-6`
- FCT: `S3LMUP_s1-6` (PVT), `PRANETV2_S3LMUP_s1-6`
- Compute-matched flips: `PRANETV2_FLIP3_s1-6`
- Eight orientations: `PRANETV2_ROT8_s1-6`
- S3SIG: `S3SIG_s1-6`

Each checkpoint directory contains:
- `PolypPVT.pth` — best epoch by five-set test mean (oracle)
- `last.pth` — final epoch checkpoint
- Some have `PolypPVT_indomain.pth` (Kvasir+ClinicDB selection)

### Dataset Organization

**Training:** 1,288 images (800 Kvasir + 488 ClinicDB)  
- Path: `./dataset/TrainDataset/images/` and `./dataset/TrainDataset/masks/`
- **No validation split:** Train_noaug.py has `--val_path` support, but it's unused (default empty string)

**Test sets:** Five sets, never used for checkpoint selection in reported runs
- Kvasir, ClinicDB, ColonDB, CVC-300, ETIS
- Path: `./dataset/TestDataset/<set>/images/` and `.../masks/`

**Validation dataset exists** (`./dataset/ValidationDataset/`), but its provenance and relationship to test sets is unclear. It was symlinked as `TestDataset_test_aside`.

**PolypGen:** External unseen-hospital data, 1,411 images (C1-C6). Closed per DEC-14.

### Checkpoint Selection Provenance

**All reported checkpoints:** Selected on five-set test mean (oracle rule per DEC-15, supervisor decision).

**Problem:** The checkpoint selection policy (Section 3 of research directive) requires validation-based selection. Using test-set-selected checkpoints for diagnostic development violates this policy. The policy states:

> "Before any diagnostic: Inspect actual splits, verify checkpoint selection provenance, identify test-oracle vs validation-selected checkpoints, document blockers if no suitable validation split exists."

**Blocker identified:** No validation-selected checkpoints exist. `--val_path` functionality exists in Train_noaug.py:323-358 but was never used (always empty string in all launchers).

### Existing Measurement Infrastructure

**Reusable:**
- `flip_gap.py` — Hard-mask disagreement measurement (1 - Dice between upright and flipped predictions)
- `eval_dice.py` — Official meanDic evaluation with threshold grid
- `feature_flip_gap.py` — Feature-level asymmetry measurements (completed, feature pull cancelled)
- `Train_noaug.py` evaluation mode and test loader
- Host abstraction in `hosts.py` for multi-network support

**Gradient diagnostics:**
- `grad_cos_check.py`, `test_fct_step.py`, `test_flip_consistency.py`
- Used in EXP-13 (gradient similarity measurement)

### Existing Evidence to Reuse

**Canonical reports in `research/reports/`:**
- DISSECTION_1288.md — FCT component dissection
- PVT_FLIPS_1288.md — Plain flips on Polyp-PVT
- FLIP_CONTROL_1288.md — Flips-only control on PraNet-V2
- ORIENT_1288.md — Plain flips and eight orientations
- FEATURE_FLIP_GAP_1288.md, FEATURE_ORIGIN_1288.md
- GRAD_COS_1288.md
- Plus 12 more reports covering λ sweeps, margin sweeps, compute control, etc.

**Key findings already established:**
1. Plain flips beat vanilla by +3.01 points on PraNet-V2 (6/6 seeds, ORIENT_1288.md)
2. FCT vs plain flips: no difference shown at six seeds on either network
3. Three supervised views do not beat compute-matched random flips
4. Consistency term adds +0.0016 over views alone (not significant, DISSECTION_1288.md)
5. Flip gap reduced: Vanilla 15.6% → FLIP1 11.4% → FCT 10.3% (PraNet-V2)
6. Feature flip asymmetry inherited from ImageNet (FEATURE_ORIGIN_1288.md)
7. Upside-down flips change predictions more than left-right flips
8. Test-set picking inflates Polyp-PVT gains (INDOMAIN_PICK_1288.md)

**What we don't know yet:**
- Whether residual flip gap (8-11%) represents geometry differences, confidence differences, or both
- Whether transformed views contain complementary error information
- Spatial/structural decomposition of remaining errors
- Whether cross-view signals are informative beyond supervised BCE
- Why FCT gradients don't improve segmentation despite reducing flip gap

### Code Structure

- `Train_noaug.py` — Main training script, 1,222 lines
  - Lines 393-552: `_fct_v2_step` (FCT implementation)
  - Lines 581-618: `_flip_control_step` (plain flips control)
  - Lines 323-358: `evaluate_all` (five-set scoring with optional val_path)
  - Lines 148, 152: `_hflip`, `_vflip` (tensor flip operations)
- `hosts.py` — Network adapter abstraction
- Evaluation mode deterministic, uses `model.eval()` and test_dataset loader

### Missing Data

- No intermediate training checkpoints (only best + last)
- Validation Dice trajectories not logged
- No validation-selected checkpoints
- No existing cross-view prediction caches
- No per-image error decompositions

---

## Phase 0 Resolution: Checkpoint Selection Policy

**Blocker:** All existing checkpoints violate the validation-based selection requirement.

**Options:**

1. **Use last checkpoints for training-data exploratory diagnostics**
   - Pros: Available immediately, no retraining, provides exploratory evidence
   - Cons: Not validation-selected, training data may not reflect test behavior
   - Label clearly as "exploratory training-data diagnostics, last checkpoint"

2. **Use test-oracle checkpoints with explicit policy exception**
   - Pros: These are the published checkpoints, matches reported numbers
   - Cons: Violates stated policy, risks overfitting diagnostic design to test sets
   - Requires owner approval and clear documentation

3. **Carve validation split and retrain**
   - Pros: Clean validation-based selection
   - Cons: 60+ GPU-hours to retrain all seeds, loses comparability with existing evidence
   - Delays all diagnostics until retraining completes

4. **Use existing ValidationDataset if provenance is clean**
   - Needs investigation: What is ValidationDataset? Where did it come from? Is it independent of test sets?

**Recommended path:** Option 1 (last checkpoints for training data) + Option 4 investigation, with owner approval to use test-oracle checkpoints for limited test-data measurements where necessary, clearly documented.

---

## Phase 1: Existing Evidence Summary

### Key Quantitative Results (from canonical reports)

**PraNet-V2 (meanDic, five-set, last 10 evaluations, seeds 1-6):**
- Vanilla: baseline
- FLIP1 (plain flips): +3.01 [+2.33, +3.69], 6/6 seeds
- FLIP3 (3x compute): +2.44 [+1.31, +3.56] over vanilla, 6/6 seeds
- Views alone (S3E): −1.08 [−2.32, +0.16] vs FLIP3, 1/6 seeds (no difference)
- FCT (S3LMUP): −0.03 [−1.04, +0.99] vs FLIP3, 3/6 seeds (no difference)
- ROT8 vs FLIP1: +0.44 [−0.62, +1.50], 4/6 seeds (no difference)

**Polyp-PVT (meanDic, five-set, last 10 evaluations, seeds 1-6):**
- Vanilla: baseline
- FLIP1: +0.03 [−0.64, +0.69], 4/6 seeds (no difference shown on five test sets)
- FCT vs FLIP1: +0.40 [−0.22, +1.02], 4/6 seeds (no difference shown)
- Views alone vs FLIP1: +0.56 [−0.72, +1.85] (exploratory, not pre-registered)

**Oracle (best epoch) results differ but show similar pattern — test-set selection inflates gains.**

**Flip gap (test mean, oracle checkpoints):**

| Arm | PraNet-V2 | Polyp-PVT |
|-----|-----------|-----------|
| Vanilla | 15.59% | 12.47% |
| FLIP1 | 11.42% | 8.03% |
| Views alone | 10.08% | 7.79% |
| FCT | 10.25% | 7.47% |
| FLIP3 | 9.77% | — |
| ROT8 | 10.65% | — |

**Interpretation:** Flip gap reduced substantially, but Dice improvement absent (PraNet-V2) or unreliable (Polyp-PVT).

### Rejected Directions

Per Section 4 of research directive, the following must not be automatically reopened:
- Additional λ or margin sweeps (EXP-04, EXP-05 — insensitive)
- Recombining existing consistency pulls (DISSECTION_1288.md — no measurable effect)
- More orientations without new mechanism (EXP-15 — ROT8 added nothing)
- EMA without new evidence (reported as not helping)
- Feature-level alignment (EXP-11 — cancelled, overwrites ImageNet asymmetry)
- Cross-view sharpness optimization (EXP-13 — dropped before training)
- Shading removal (Gate A not yet run, hypothesis under test)

---

## Phase 2: Literature Investigation (In Progress)

### Target Mechanisms for Evidence Review

Per Section 15 of research directive, prioritize:

1. **Fully supervised consistency regularization**
   - MaxUp (ICLR 2021)
   - Augmentation consistency vs data augmentation controls
   - Semi-supervised consistency (Mean Teacher, FixMatch) — distinguish from supervised setting

2. **Transformation robustness and equivariance**
   - Transformation equivariance in medical imaging
   - Test-time augmentation vs training-time consistency
   - Augmentation invariance guarantees

3. **Hard-example and worst-view optimization**
   - Loss Max-Pooling for Semantic Image Segmentation
   - Focal Loss and hard-pixel mining
   - Minimax optimization over transformations

4. **Supervised self-distillation**
   - Knowledge distillation without separate teacher
   - Confidence-graded self-supervision
   - Relation to S3SIG results

5. **Cross-view complementary knowledge**
   - Multi-view ensemble diversity
   - Oracle analysis methodologies
   - Complementary error patterns

6. **Boundary and structural segmentation errors**
   - Boundary-weighted losses in medical segmentation
   - Topological correctness
   - Connected component and fragmentation metrics

7. **Confidence calibration in medical imaging**
   - Calibration vs discrimination
   - Monotonic rescaling vs geometric differences
   - Reliability diagrams

8. **Polyp-specific augmentation studies**
   - PRISM, MCGNet, PraNet, etc.
   - What augmentations are standard in polyp segmentation?
   - Published augmentation ablations

### Evidence Documentation Format

For each mechanism, record:
1. Problem addressed
2. Mathematical formulation
3. Supervised vs semi-supervised
4. Augmentation control present?
5. Compute-matched control?
6. Metric improved (Dice, IoU, boundary F-score, etc.)
7. Component isolation (ablation study quality)
8. Failure cases and limitations
9. Applicability to FCT evidence
10. Already tested/rejected in this repository?
11. DOI, official repository, publication venue

**Output:** Research evidence matrix in `research/notes/2026-12-07_literature_matrix.md`

---

## Phase 2: Pre-registered Diagnostic Plan (Draft)

### Measurement Scope

**Populations:**
- Primary: PVT_FLIP1_s1-6, PRANETV2_FLIP1_s1-6 (plain flips, the baseline to beat)
- Reference: Vanilla, S3LMUP (FCT), S3 (views alone), FLIP3, ROT8 where available
- Checkpoints: Last epoch for training-data diagnostics; test-oracle for test-data measurements (requires approval)

**Data splits:**
- Training data: 1,288 images (exploratory diagnostics, no checkpoint selection)
- Test sets: Five sets (limited measurements, oracle checkpoints with documented policy exception)
- Validation: To be determined based on ValidationDataset investigation

### Shared Inference Pipeline (Measurement foundation)

**Design:**
- For each image, obtain predictions from: original, horizontal flip, vertical flip
- Inverse-transform predictions back to original orientation (exact tensor ops)
- Retain per-image: raw logits, sigmoid probs, binary masks @ 0.5, min-max normalized probs, ground truth, image ID, dataset, network, arm, seed, checkpoint ID
- Reuse predictions across all compatible measurements
- Streaming aggregation to manage memory
- Verification: eval mode, deterministic, spatial alignment exact

**Output schema (HDF5 or npz per checkpoint):**
```
image_id: str
dataset: str  # train, Kvasir, etc.
network: str  # pvt, pranetv2
arm: str
seed: int
checkpoint: str  # last, oracle, etc.

# Predictions (H x W for each)
logit_I, logit_H, logit_V: float32
prob_I, prob_H, prob_V: float32  # sigmoid(logit)
mask_I, mask_H, mask_V: bool  # prob > 0.5
prob_I_norm, prob_H_norm, prob_V_norm: float32  # min-max per image
gt_mask: bool  # ground truth
```

**Compute estimate:** 
- ~12 checkpoints × 1,288 train images × 3 orientations = 46k forward passes
- ~12 checkpoints × ~1,500 test images × 3 orientations = 54k forward passes
- Estimated 2-4 GPU-hours total (batch inference, single RTX or similar)
- Storage: ~2-4 GB compressed

### Measurement A: Reflection Inconsistency and Calibration

**Hypotheses:**
- H_A1: Hard-mask flip gap (existing measure) captures spatial disagreement
- H_A2: Disagreement is concentrated near threshold 0.5 (threshold artifact)
- H_A3: Soft disagreement (probability space) differs from hard disagreement
- H_A4: Min-max normalization substantially reduces disagreement (confidence vs geometry)
- H_A5: Cross-view predictions maintain correct foreground/background ranking

**Measurements:**
1. Hard-mask flip gap (reproduce existing flip_gap.py exactly, smooth=1)
2. Disagreement vs threshold curve (Dice at thresholds [0.3, 0.4, 0.5, 0.6, 0.7])
3. Soft disagreements: MAE, MSE, soft Dice, logit L2, Jensen-Shannon divergence
4. Calibration analysis: disagreement before/after min-max norm per image
5. Ranking metrics: AUROC, AP for foreground/background separation
6. Brier score and reliability vs ground truth

**Primary outcome:** Determine if residual flip gap is spatial geometry or confidence calibration.

**Decision criteria:**
- If >50% of hard disagreement disappears under ranking metrics → mostly calibration (Case A)
- If <20% reduction under normalization → genuine spatial disagreement
- If concentrated near threshold 0.5 → threshold artifact

### Measurement B: Numerical Floor and Spatial Instability

**Hypotheses:**
- H_B1: Identity pass yields bit-exact outputs (numerical sanity)
- H_B2: Flip round-trip is exact (transformation sanity)
- H_B3: One-pixel translation induces measurable disagreement (spatial instability baseline)
- H_B4: Cross-seed disagreement quantifies training stochasticity
- H_B5: Reflection disagreement >> translation disagreement (meaningful signal vs noise)

**Measurements:**
1. Identity control: Same input twice, measure output difference (should be 0)
2. Round-trip: Flip prediction without network pass, verify exact reconstruction
3. Translation sensitivity: Shift input by 1 pixel (h/v), measure disagreement excluding padding
4. Cross-seed: Same network/arm, different seed, same image → disagreement distribution
5. Reflection vs translation comparison: Paired analysis, stratify by lesion size

**Primary outcome:** Establish numerical floor and ordinary spatial variability baseline.

**Decision criteria:**
- Identity and round-trip must be exact (else implementation bug)
- Translation disagreement is baseline for "ordinary local instability"
- Reflection > 2× translation disagreement → meaningful signal (else Case B: mostly instability)

### Measurement C: Cross-View Error Complementarity

**Hypotheses:**
- H_C1: Transformed views make errors on different pixels (complementary information)
- H_C2: Oracle fusion (best pixel per view) substantially improves Dice
- H_C3: Simple fusion (mean/median) captures some oracle benefit
- H_C4: Shared errors dominate over orientation-specific errors (Case C: mostly shared)

**Measurements:**
1. Pixelwise correctness patterns: Both correct, I correct + H wrong, I wrong + H correct, both wrong (extend to 3-view patterns)
2. Shared vs specific errors: Shared FN/FP area, specific FN/FP area, correctable fraction
3. Best whole-view oracle: Max Dice among {I, H, V} per image
4. Pixelwise hard oracle: Select correct pixel whenever any view is correct → measure Dice
5. Pixelwise soft oracle: Select prob closest to GT per pixel → measure BCE, Dice, meanDic
6. Deployable fusion: Mean prob, mean logit, median prob, majority vote (reference only, not TTA proposal)

**Primary outcome:** Quantify complementary error information across orientations.

**Decision criteria:**
- Pixelwise oracle improvement >2 points → substantial complementary errors (Case B)
- <0.5 points → mostly shared errors (Case C)
- Stratify by foreground/background and boundary/interior

### Measurement D: Spatial and Structural Error Decomposition

**Hypotheses:**
- H_D1: Disagreement concentrates at boundaries (Case D: boundary instability)
- H_D2: Small polyps have disproportionate disagreement
- H_D3: Errors are fragmentation vs complete misses vs false positives
- H_D4: Few images account for most Dice loss

**Measurements:**
1. Boundary bands: Use GT distance transform, define bands [0-2px, 2-5px, 5+px], measure disagreement and errors per band
2. Lesion size stratification: Quantiles of GT foreground area, measure disagreement and Dice per stratum
3. Connected components: Complete miss rate, FP component count, fragmentation, largest-component coverage
4. Boundary metrics: Boundary F-score, symmetric surface distance, HD95 where valid
5. Error concentration: Lorenz curve, what fraction of images accounts for 50%/80% of Dice loss?

**Primary outcome:** Identify dominant failure modes (boundary, small lesions, fragmentation, complete misses).

**Decision criteria:**
- >60% of disagreement in boundary band → Case D (boundary instability)
- Error concentration: If top 10% images account for >50% loss → tail-heavy errors
- Component analysis: High fragmentation → oversegmentation; high miss rate → undersegmentation

### Measurement E: Relationship to Segmentation Accuracy

**Hypotheses:**
- H_E1: Flip gap correlates with segmentation accuracy (gap = diagnostic of poor segmentation)
- H_E2: Flip gap independent of accuracy (gap = robustness characteristic, not accuracy)
- H_E3: Oracle headroom (best view - current) correlates with flip gap

**Measurements:**
1. Per-image: Dice_I (upright vs GT), Dice_H (horizontal vs GT), Dice_V (vertical vs GT)
2. Flip gap: 1 - Dice(M_I, M_H), 1 - Dice(M_I, M_V)
3. Accuracy degradation: Dice_I - Dice_H, Dice_I - Dice_V
4. Spearman correlations:
   - Gap vs original Dice
   - Gap vs transformed Dice
   - Gap vs worst-view Dice
   - Gap vs oracle headroom
   - Gap vs meanDic (official metric)
5. Control for: lesion size, network, seed, dataset, baseline difficulty
6. Account for clustering (repeated measures per image across seeds)

**Primary outcome:** Determine if flip gap identifies accuracy-relevant problems.

**Decision criteria:**
- |ρ| > 0.5 and p < 0.001 → strong association (gap diagnostic of accuracy)
- |ρ| < 0.2 → gap mostly independent (Case: robustness ≠ accuracy)

### Measurement F: Information Beyond Supervised Loss

**Critical question:** Would disagreement-guided learning be redundant with BCE?

**Hypotheses:**
- H_F1: Cross-view disagreement correlates with supervised BCE (redundant signal)
- H_F2: Disagreement identifies consequential errors beyond high-loss pixels
- H_F3: Disagreement + BCE predicts validation error better than BCE alone

**Measurements:**
1. Per-pixel supervised signals: BCE, existing boundary weights, GT-relative error, Dice loss, weighted IoU
2. Per-pixel cross-view signals: Prob disagreement, hard disagreement, variance, worst-view error
3. Incremental information: 
   - Compare disagreement ranking vs BCE ranking for top-k hard pixels
   - Logistic regression: predict pixel correctness from BCE vs BCE+disagreement (AUC comparison)
   - Image-level: Predict validation Dice from train loss vs train loss + train disagreement (R² comparison)
4. Use matched selection budgets (top 10% by each signal)
5. Avoid train-test leakage: Fit on training subset, validate on held-out training images

**Primary outcome:** Quantify incremental predictive value of cross-view disagreement.

**Decision criteria:**
- AUC(BCE+disagreement) - AUC(BCE) < 0.01 → redundant (Case G: no incremental info)
- Improvement > 0.05 and significant → disagreement informative beyond supervised loss
- Compare against standard hard-example mining

### Measurement G: Exact FCT Gradient Analysis

**Hypotheses:**
- H_G1: Consistency gradients are rescaled supervised gradients (redundant)
- H_G2: Consistency frequently opposes supervised gradients (counterproductive, Case F)
- H_G3: Consistency gradient magnitude << supervised gradient
- H_G4: S3SIG's confidence grading changes gradient distribution meaningfully

**Measurements:**
1. Gradient decomposition: Separate g_sup, g_upright_pull, g_flipped_pull, g_full_consistency
2. Gradient magnitudes: Norms, ratios, by model stage and head
3. Gradient alignment: Cosine similarities, frequency of opposing directions
4. Corrective vs counterproductive: Where does consistency reinforce vs oppose supervised BCE?
5. Spatial distribution: Gradient contribution on foreground/background/boundary/interior/shared errors/specific errors
6. S3SIG comparison: Does confidence grading yield different gradient patterns vs default FCT?
7. Implementation check: Verify `reduce='none'` behavior in PyTorch environment

**Data:** Small representative sample of training batches (10-20 batches × 16 images), diagnostic backward passes only (no optimizer updates).

**Primary outcome:** Determine if consistency gradients provide useful signal distinct from supervision.

**Decision criteria:**
- Cosine(g_cons, g_sup) > 0.9 → mostly redundant (Case E)
- Cosine < 0 on >20% of pixels → frequently counterproductive (Case F)
- Spatial analysis: If consistency gradients concentrate on already-correct regions → wasted signal

### Measurement H: Training Dynamics

**Uses existing logs only** (no new GPU inference required).

**Measurements:**
1. Per-arm trajectories: Five-set mean over epochs (from logs_*.txt)
2. Consistency loss trajectories
3. Teacher selection fractions (lag-or-margin activation)
4. Gradient diagnostics from existing logs
5. Checkpoint stability: Performance variance near best epoch
6. Early vs late training: First 25%, last 25% epochs
7. Seed-to-seed variability

**Primary outcome:** Determine if consistency changes optimization dynamics, generalization, or stability.

**Limitations:** Intermediate checkpoints unavailable (only best + last). Cannot measure within-epoch dynamics or detailed trajectory analysis.

---

## Compute Estimate (Phase 3-5)

### Inference for Shared Pipeline
- 12 checkpoints × ~2,800 images × 3 orientations = ~100k forward passes
- Batch size 16, ~6,250 batches
- Estimated 2-4 GPU-hours (RTX 2080 Ti or similar)
- Storage: 2-4 GB compressed

### Gradient Analysis (Measurement G)
- 2 networks × 2 arms × 20 batches × 16 images = 1,280 backward passes
- Estimated 0.5-1 GPU-hour
- Storage: <100 MB

### Total Phase 3-5 Estimate
- **GPU time:** 3-5 hours
- **Storage:** 2-5 GB
- **Implementation time:** 5-10 hours (CPU testing, schema design, verification)
- **Analysis time:** 10-20 hours (statistical analysis, visualization, reporting)

### Smoke Test (Phase 4)
- 1 checkpoint × 100 images × 3 orientations
- Verify: Spatial alignment exact, transformations invertible, schema correct, inference deterministic
- Expected duration: 5 minutes

---

## Open Questions and Decisions Needed

### 1. Checkpoint Selection Policy Resolution (BLOCKER)

**Question:** Proceed with last checkpoints for training-data diagnostics + test-oracle checkpoints for limited test measurements (documented exception)?

**Options:**
- A: Approved — proceed with last checkpoints + documented test-oracle exception
- B: Carve validation split first (delays 2-4 weeks)
- C: Investigate existing ValidationDataset provenance first
- D: Different approach (specify)

### 2. ValidationDataset Investigation

**Question:** What is `./dataset/ValidationDataset/`? Is it independent of test sets? Can it be used for checkpoint selection?

**Action:** Inspect ValidationDataset contents, trace its origin, determine if suitable.

### 3. Measurement Prioritization

**Question:** Run all measurements A-H, or prioritize subset?

**Recommendation:** 
- Phase 3: Shared pipeline + Measurements A, B, C (foundation: what is flip gap, is there complementary info?)
- Phase 4: Measurements D, E, F (spatial structure, accuracy relationship, information content)
- Phase 5: Measurements G, H (gradients, dynamics)
- Each phase has go/no-go decision point based on findings

### 4. Hypothesis Pre-Registration

**Question:** Approve measurement definitions, decision criteria, and statistical procedures before seeing results?

**Recommendation:** Yes — commit pre-registered plan to repository before GPU runs (DEC-27 + this document).

### 5. Literature Review Completion

**Question:** Complete literature matrix before or in parallel with diagnostics?

**Recommendation:** Parallel — basic lit review (MaxUp, Loss Max-Pooling, MCGNet, PRISM, boundary losses) before Phase 3; expanded review during analysis.

---

## Next Actions

**Immediate (Phase 2 completion):**
1. Investigate ValidationDataset provenance and suitability
2. Complete basic literature review (MaxUp, hard-example mining, boundary losses, polyp augmentation papers)
3. Record literature evidence matrix in `research/notes/2026-12-07_literature_matrix.md`
4. Finalize pre-registered diagnostic plan with owner feedback
5. Obtain owner approval for checkpoint selection policy resolution

**After approval (Phase 3):**
1. Implement shared inference pipeline with CPU unit tests
2. Implement Measurements A, B, C with CPU tests on synthetic data
3. Document expected output schemas
4. Run smoke test (1 checkpoint × 100 images)

**After smoke test (Phase 4-5):**
1. Execute approved measurements
2. Analyze results against pre-registered hypotheses
3. Generate diagnostic results report
4. Proceed to Phase 6-7 (deduction and brainstorming)

---

## Risk: Not Following Diagnostic Direction

**Skipped:** No manual modification, recombination of existing terms, or intuition-based proposals.

**Required:** Every subsequent mechanism must follow from verified evidence in Measurements A-H and literature scrutiny.

**Diagnostic decision framework** (Section 17 of directive) provides hypothetical paths, but actual direction determined by observed findings, not predetermined.

---

## Files to Create

1. `research/notes/2026-12-07_literature_matrix.md` — Literature evidence (Phase 2, in progress)
2. `research/notes/2026-12-07_diagnostic_plan.md` — This document, finalized after owner feedback
3. `research/decisions/DEC-27.md` — Decision record (created)
4. `diag_pipeline.py` — Shared inference pipeline (Phase 3)
5. `diag_measurements.py` — Measurement implementations (Phase 3)
6. `test_diag_measurements.py` — CPU unit tests (Phase 3)
7. `research/reports/DIAG_RESULTS_<date>.md` — Results report (Phase 5)
8. `research/notes/2026-12-07_research_directions.md` — Post-diagnostic deduction (Phase 6)

---

**Status:** Audit complete. Checkpoint selection blocker identified. Awaiting owner feedback on policy resolution and measurement prioritization before proceeding to Phase 3.

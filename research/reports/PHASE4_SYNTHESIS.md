---
type: report
title: Phase 4-5 Evidence Synthesis and Competing Mechanistic Hypotheses
date: 2026-12-08
status: Complete
---

# Phase 4-5: Evidence Synthesis and Competing Mechanistic Hypotheses

**Date:** 2026-12-08
**Scope:** Integration of measurements A-H (validation-selected checkpoints, train+val splits, 6 seeds, Polyp-PVT + PraNet-V2) into a mechanistic account of what flip-consistency training does, with competing hypotheses and a discriminating next experiment.
**Data status:** All measurements below were computed on validation-selected checkpoints produced after the Phase 1 contamination audit. Numbers are the corrected, post-audit values. Exploratory items are flagged inline.

## Executive summary

The measurements give a coherent picture: flip disagreement between views exists, is geometric rather than confidence-driven, and is carried by structured mid-size errors concentrated at the polyp boundary and in hard validation images. Yet the label-free information in the flipped view — the thing FCT's consistency term was supposed to exploit — is not recoverable by the obvious label-free operation (mean fusion, ≈ 0 Dice change, measurement C). The disagreement that exists lives in pixels where neither view is confident, so pulling views together in prediction space has nothing to grab. This is consistent with the prior result that the consistency term adds nothing measurable beyond the flipped views themselves. The surviving mechanistic account of FCT's residual gain is a training-dynamics one: three supervised views slow and stabilize convergence (measurement H), and flips act as augmentation. Four hypotheses are stated below; the best supported is H2 (flips-as-augmentation with a dynamics side effect), and the minimum discriminating experiment is a supervised-fusion oracle test.

## 1. Evidence synthesis

### 1.1 What the flipped view is, prediction-wise

**Disagreement is real but small and geometric.** The upright and flipped predictions disagree on 1.2-1.6% of pooled pixels on train and 3.5-5.2% on validation (measurement A). Min-max normalization of predictions reduces this disagreement by exactly 0.0% (measurement A), which is the key negative result: the disagreement is not a matter of one view being better calibrated or more confident. It is a difference in *where* the two views place the mask boundary. This is confirmed by measurement B: the flip transformation chain is bit-exact, with the identity control at exactly 0.0 — so none of the observed disagreement is numerical noise introduced by the pipeline itself.

The two views nevertheless rank foreground nearly identically: Spearman rank correlation 0.74-0.90 and FG/BG AUROC ~0.9997 on both views (measurement A). So each view separates foreground from background almost perfectly in the ranking sense; disagreement is confined to a thin band of pixels near the decision boundary.

### 1.2 Where the disagreement lives, structurally

Measurement D localizes it:

- **Train errors are tiny and peripheral.** Median 1 px, 85-93% of error blobs ≤ tiny, 79-81% at the mask periphery. This is the signature of boundary jitter on easy in-domain images.
- **Validation errors are larger and central.** FN errors of mean size 53-71 px, only 46% peripheral — i.e., errors have moved inward, into the polyp body, on unseen-hospital data.
- **Correctability scales with error size.** Tiny blobs (≤10 px): 60-64% correctable by the flipped view; small (10-50 px): 88%; medium/large (>200 px): 95-100%. The flipped view recovers almost all of the large, central, hard validation misses.
- **Validation FPs sit at the periphery (83-87%)**, so the flipped view's complementary errors are of the opposite kind from the upright view's.

**Complementarity is real but not free.** The pooled correctable fraction is 24-37% (measurement C) and the pixelwise hard oracle gain is +1.8 to +3.5 Dice points on validation — but the *whole-view* oracle is only +0.75 to +2.1 points, and *mean fusion*, the label-free operation, gives ≈ 0 (+0.0 to -0.3). In plain terms: knowing which pixels to take from which view is worth up to ~3 Dice points, but no label-free rule we tested can find those pixels. Averaging just cancels complementary errors back out.

### 1.3 What disagreement predicts about difficulty

Measurement E: per-image flip gap correlates -0.89 to -0.95 (Pearson) with Dice. Images where the views agree are easy (Q1: Dice 0.990); images where they diverge are hard (Q4: Dice 0.973). The per-pixel correlation is much weaker (-0.48), which matches the structural finding: at the pixel level, disagreement marks a thin boundary band, not a broad quality signal.

Measurement F (corrected framing): on validation, 76-94% of the disagreement variance is unexplained by the supervised structure loss. This is 1-R², not a test of predictive utility — it says disagreement and supervised loss are largely orthogonal signals on validation data, i.e., disagreement tracks something the supervised loss does not. Flag: the F measurement is the weakest link in the chain (exploratory; the R² framing was corrected mid-analysis and its interpretive weight is limited).

### 1.4 What training does with three views

Measurement H (from the 171 prior log files): vanilla converges around epoch 58, FCT around epoch 71, and FCT's peak Dice is 0.8685 against vanilla's 0.8450. Three supervised views at the same total budget mean each epoch effectively sees three presentations of the underlying image set; the delayed convergence is consistent with a slower, more regularized trajectory.

### 1.5 The coherent picture

Putting A-F together: the flipped view contains *label-free complementary information* concentrated in mid-to-large, central, hard validation errors (D, C), and disagreement itself is a near-perfect difficulty marker (E). But that information is accessible only with a selector that knows which view is right where (C's oracle vs fusion gap) — and FCT's consistency term is not such a selector; it is a symmetric pull toward the more confident view, and the disagreement is explicitly *not* confidence-based (A: normalization removes 0.0% of it). Meanwhile the flips themselves, as augmentation, demonstrably carry 76-86% of FCT's unseen-hospital gain (CLM-07, prior), and the three-view schedule stretches convergence (H). So the mechanistic story the evidence supports is: **flips do the work as augmentation; the consistency pull has no exploitable signal in prediction space to work with, because the disagreement is geometric and sits at the boundary of confidence.**

The one genuine open thread is measurement E/F: flip disagreement is a strong, supervised-loss-orthogonal difficulty signal. Nothing in FCT as implemented uses it as such. That is a research observation, not a defense of FCT.

## 2. Competing mechanistic hypotheses

Each hypothesis states: claim, supporting evidence, contradicting evidence, and a falsification criterion. All hypotheses concern the mechanism of FCT's gain over vanilla and over plain flip augmentation.

### H1 — Selector hypothesis: the consistency term acts as a per-pixel view selector

**Claim.** FCT's label-directed consistency pull functions as an implicit ensemble: where the upright view is confident, it anchors the flipped view's errors, capturing part of the +1.8 to +3.5 Dice-point oracle complementarity (measurement C).

**Supporting evidence.** C shows the complementary information exists (24-37% of pooled errors correctable; 95-100% of medium/large errors). D shows those correctable errors are structured (central, mid-size), so in principle learnable. E shows disagreement tracks difficulty, so the pull has a signal to condition on.

**Contradicting evidence.** A: the disagreement is geometric — min-max normalization removes 0.0% of it, so "where the upright is more confident" is not where the views disagree. C: label-free mean fusion, the closest label-free analogue of an averaging consistency pull, yields ≈ 0 Dice change. And the prior trained-arm results (CLM-03, CLM-06, EXP-09, EXP-16, EXP-17): the consistency term adds nothing measurable on either network at six seeds, and no pre-registered test shows FCT beating plain flips.

**Falsification criterion.** If H1 were true, the FCT-minus-views arm should beat the three-views-alone arm by a non-trivial fraction of the oracle gap (~1-3 Dice points on validation). It does not (EXP-09: +0.0018 [-0.0032, +0.0067], interval straddles zero). Additionally, one can run the supervised-fusion oracle: train a tiny per-pixel selector on *train* disagreement maps and measure how much of the validation oracle it recovers; if a supervised selector recovers little, no unsupervised pull could have. **Verdict: effectively falsified** by the existing arms, modulo the selector test below.

### H2 — Augmentation-plus-dynamics hypothesis: flips work as data augmentation, three views slow and stabilize convergence

**Claim.** FCT's gain is the flips' gain (augmentation over orientation diversity, CLM-07: 76-86% of the unseen-hospital improvement), with a residual from the three-view schedule's effect on convergence: more presentations per image, later convergence (epoch 71 vs 58), higher peak (0.8685 vs 0.8450).

**Supporting evidence.** H: FCT converges ~13 epochs later and peaks 2.35 Dice points higher. The three views at fixed compute triple the effective presentations. Prior: random flips match the three views (CLM-04), ROT8 vs FLIP1 no difference (EXP-15), so it is augmentation quantity, not the specific orientation set. C: since the label-free information is not fusable, there is nothing else for the consistency term to do — the augmentation channel is the only large one left.

**Contradicting evidence.** The 2.35-point peak-Dice gap between FCT and vanilla (H) is larger than the flip-augmentation share would suggest if plain flips give only 76-86% of FCT's gain — though the residual (14-24%) is small and the peak-Dice numbers come from the pre-audit log files, so their absolute calibration is uncertain. Also, the compute control (COMPUTE_CONTROL_1288) showed vanilla trained three times as long does not close the gap, so the dynamics benefit is not merely "more epochs."

**Falsification criterion.** A pre-registered head-to-head of FCT against plain flip augmentation at matched compute and matched convergence budget (early-stopped at each arm's own optimum), 6 seeds. If plain flips match FCT within the 95% interval, H2 fully accounts for the gain. EXP-16 ran this on Polyp-PVT and found no difference shown — consistent with H2; the missing piece is the same test on PraNet-V2 at matched convergence (EXP-14 was at FCT compute but not convergence-matched).

### H3 — Difficulty-gating hypothesis: the consistency pull regularizes hard images specifically

**Claim.** The consistency term's effect is not per-pixel selection but per-*image*: on hard images (high flip gap, Q4), the extra pull suppresses the unstable boundary that measurement E associates with low Dice, so FCT's gain concentrates on hard/unseen-domain images.

**Supporting evidence.** E: flip gap predicts Dice at r = -0.89 to -0.95; hard images are exactly where views diverge, and a consistency pull is a stronger constraint there. F: 76-94% of disagreement variance is orthogonal to the supervised loss, so the pull adds gradient signal the supervised loss does not cover — most of it on hard images. D: validation errors (hard case) are exactly the mid-size central ones with 95-100% cross-view correctability, so on hard images there is real disagreement for the pull to act on.

**Contradicting evidence.** A: the disagreement is geometric, not confidence-based — a confidence-directed pull targets the wrong pixels (confidence and disagreement are decoupled). C: mean fusion fails, which is what a pull toward the mean would approximate. The per-pixel correlation is only -0.48 (E), so at the pixel granularity where the pull operates, disagreement is only moderately tied to error. And CLM-03/EXP-09: the term adds nothing on average, which is hard to square with a concentrated hard-image gain unless it is offset by easy-image losses (no evidence of such a trade).

**Falsification criterion.** Stratified re-scoring of the existing FCT-vs-views arms by flip-gap quartile (Q1-Q4): if FCT's gain over the views-alone arm is not concentrated in Q4 (hard) images, H3 is dead. This is a re-analysis of existing checkpoints, no new training. Flag: the per-quartile breakdown has not been computed; H3 is currently exploratory and unfavored.

### H4 — Compute-schedule hypothesis: the gain is a checkpoint-selection artifact of stretched training

**Claim.** FCT's advantage over vanilla exists only because the three-view schedule stretches the effective training trajectory (H: 71 vs 58 epochs), and the checkpoint rule (best five-set epoch, DEC-15) samples FCT from a later, flatter part of the curve, while vanilla's shorter trajectory peaks earlier and noisier.

**Supporting evidence.** H: the convergence-epoch difference is 13 epochs and FCT peaks higher — stretched, regularized trajectories typically both. The in-domain re-pick result (EXP-12, CLM-10) showed Polyp-PVT's vanilla-vs-FCT gap depends on test-set selection at checkpoint picking, proving the gain is sensitive to selection procedure in at least one network.

**Contradicting evidence.** The compute control (COMPUTE_CONTROL_1288): vanilla trained three times as long did not match FCT, so time alone is not the channel. The audit-era arms use validation-based checkpoint selection, and the FCT-beats-vanilla result (CLM-01) survives the oracle rule. The epoch-picking lesson (CLM-10) was about *which epoch* is picked, not that the trajectory difference is fake.

**Falsification criterion.** Compare per-epoch validation Dice curves (already in the logs) for peak height at matched validation-epoch index, and use the December primary rule (last 10 evaluations, DEC-20) for both arms: if FCT's advantage holds under the last-10 rule on both networks, H4 is excluded. This is pure re-analysis of existing logs.

## 3. Ranking of support

1. **H2 (augmentation plus dynamics) — best supported.** It is the only hypothesis consistent with every measurement: the geometric, unfusable disagreement (A, B, C) leaves augmentation as the main channel; H supplies the dynamics mechanism; the trained-arm comparisons (CLM-04, EXP-15, EXP-16) put the augmentation channel at 76-86%+ of the gain.
2. **H4 (schedule/selection artifact) — partially supported, testable for free.** EXP-12 gives it one real data point on Polyp-PVT, but the compute control counts against it. Resolvable by log re-analysis.
3. **H3 (difficulty gating) — exploratory, currently unfavored.** The E and F measurements give it a live thread, but A and C cut against its pixel-level mechanism. Resolvable by stratified re-scoring of existing checkpoints.
4. **H1 (selector) — effectively falsified.** The oracle complementarity it needs is real (C, D) but the confidence-directed pull cannot access it (A), the trained arms show no such gain (EXP-09, EXP-16, EXP-17), and label-free fusion recovers nothing (C).

## 4. Recommended next experiment: the minimum discriminating experiment

The measurements have already separated H1 from the rest. The live question is H2 vs H3 vs H4, and the cheapest first step requires **no new training at all**:

**Experiment 1 (free, do first): convergence- and difficulty-matched re-analysis of existing arms.**
(a) Re-score FCT vs three-views and FCT vs plain-flips arms under the last-10-evaluations rule (DEC-20) and stratified by flip-gap quartile (Q1-Q4, cut points from measurement E). (b) Extract matched-validation-epoch peak Dice from the 171 logs for the H4 test.
- If the FCT-over-flips gap appears in Q4 only, H3 revives; if it disappears under last-10, H4 revives; if neither, H2 stands alone.
- Cost: CPU, existing checkpoints and logs. Falsifies H3 or H4 (or both) outright.

**Experiment 2 (one training comparison, only if Experiment 1 leaves H2 standing): FCT vs plain flip augmentation on PraNet-V2, matched compute and matched convergence.** Six seeds, paired, pre-registered with the 95% t interval and exact permutation p (DEC-07), GPU 0 only. EXP-16 covered Polyp-PVT; PraNet-V2 at convergence-matched budget is the missing cell for the H2 confirmation. Expected outcome under H2: no difference. Any positive difference there would be the first pre-registered evidence of a consistency-term effect and would force a new hypothesis.

**Experiment 3 (optional, only if a positive residual ever appears): supervised-fusion selector.** Train a small per-pixel selector on train-split disagreement maps, apply on validation, measure Dice against the +1.8 to +3.5-point oracle. This bounds how much any label-free mechanism could ever recover, closing the H1 question definitively.

## 5. Status of claims

- **Confirmed (post-audit, measurement-level):** flip disagreement is geometric (A, B); complementary information exists but is not label-free fusable (C); it concentrates in mid-to-large central validation errors (D); disagreement predicts per-image difficulty (E).
- **Confirmed (trained-arm level, prior):** FCT beats vanilla (CLM-01); flips carry most of the gain (CLM-07); no pre-registered FCT-over-flips win (CLM-06).
- **Exploratory (not yet claim-grade):** H3 and H4; the F measurement's orthogonality framing; the peak-Dice absolute values from pre-audit logs (H).
- **Falsified:** H1 as stated, pending only the selector bound (Experiment 3) for completeness.

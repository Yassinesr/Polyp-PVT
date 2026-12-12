# A6 validation failure-view case study (12 Dec 2026)

## Scope and provenance

The local archive `runs/failure_views_A6_8ed874` contains the five largest negative and five largest positive per-image three-view fusion deltas selected from the 162-image A6 validation set. The exporter checked the recorded A6 checkpoint, manifest, protocol, validation aggregates, and prediction reproduction before writing the archive.

- Checkpoint SHA-256: `8ed8744972287cf7ad14fb89b7976380f8a7de215d774a7aea6684c6f7e70266`
- Attention mode: `legacy`
- Validation population: 162 images
- Exported cases: 10 (five worst and five best, selected by `mean_fusion - upright`)
- For all ten cases, exported upright, mean-fusion, and pixel-oracle Dice reproduce the archived JSON exactly at the exporter tolerance.
- No training, checkpoint selection, threshold search, or dataset modification was performed.

The ten cases are deliberately selected extremes. All group totals below are descriptive case-study statistics, not estimates for the full validation population.

## Per-view results

All values are normalized hard Dice (%). Delta is mean-fusion minus upright, in percentage points. Oracle headroom is the pixel-oracle upper bound minus upright; it uses ground truth per pixel and is not deployable.

| Case | Group | Upright | H-flip | V-flip | Mean fusion | Delta | Pixel-oracle headroom |
|---|---|---:|---:|---:|---:|---:|---:|
| cju7csvlb22fr0850lvm45n3x.png | Worst #1 | 75.53 | 35.46 | 42.72 | 42.10 | -33.43 | +0.83 |
| cju7ey10f2rvf0871bwbi9x82.png | Worst #2 | 87.97 | 68.05 | 68.96 | 69.54 | -18.43 | +0.31 |
| 208.png | Worst #3 | 89.93 | 72.53 | 72.38 | 73.72 | -16.22 | +0.63 |
| 74.png | Worst #4 | 88.81 | 73.29 | 75.82 | 76.87 | -11.95 | +2.05 |
| cju84dsvaklpx098750hp83x4.png | Worst #5 | 59.38 | 52.28 | 40.26 | 52.49 | -6.89 | +0.66 |
| 70.png | Best #1 | 80.24 | 88.86 | 93.18 | 90.67 | +10.43 | +16.30 |
| 213.png | Best #2 | 85.06 | 91.09 | 93.45 | 91.60 | +6.53 | +9.69 |
| cju2uokeg5jm20799xwgsyz89.png | Best #3 | 79.80 | 84.63 | 86.87 | 84.56 | +4.76 | +8.06 |
| cju2y5zas8m7f0801d34g5owq.png | Best #4 | 83.60 | 89.02 | 88.51 | 88.22 | +4.62 | +6.34 |
| ck2bxqz3evvg20794iiyv5v2m.png | Best #5 | 25.83 | 28.78 | 76.35 | 30.30 | +4.48 | +67.42 |

## What the masks show

### 1. Under-segmentation by transformed views

In `208.png`, upright Dice is 89.93%, while H/V are 72.53% and 72.38%. Both transformed masks retain a smaller portion of the annotated lesion. Their mutual IoU is 0.924: they agree strongly with each other, but are jointly worse than upright.

The same pattern appears in `cju7csvlb22fr0850lvm45n3x.png` and `74.png`. For the first case, the upright prediction is 75.53%, H/V are 35.46%/42.72%, and the pixel oracle adds only 0.83 pp over upright. There is very little recoverable complementary information in that case.

### 2. Over-segmentation by transformed views

In `cju7ey10f2rvf0871bwbi9x82.png`, upright has 5,255 false-positive pixels; H/V have 18,126/17,421. Their predicted foreground areas are approximately 1.92x and 1.89x the ground-truth area, versus 1.27x for upright. H/V mutual IoU is 0.955, but both are wrong in a similar way.

This is a direct counterexample to treating high cross-view agreement as evidence of correctness.

### 3. Genuine complementary predictions

The positive cases show that transformed views can correct upright errors. In `70.png`, H/V reach 88.86%/93.18% versus upright 80.24%. In `213.png`, they reach 91.09%/93.45% versus upright 85.06%.

The strongest outlier is `ck2bxqz3evvg20794iiyv5v2m.png`: V-flip reaches 76.35% while upright/H-flip are 25.83%/28.78%. Three-view mean fusion reaches only 30.30%. The pixel oracle is 93.25%, showing substantial per-pixel complementarity, but this oracle uses ground truth and cannot be used as an inference-time selector.

## Pixel repair/damage accounting

Repair means a pixel wrong in upright becomes correct in the transformed view. Damage means a pixel correct in upright becomes wrong. Both require ground truth and are retrospective diagnostics.

| Selected group | H repairs | H damage | V repairs | V damage |
|---|---:|---:|---:|---:|
| Five worst | 1,152 | 61,491 | 1,949 | 67,686 |
| Five best | 19,145 | 2,341 | 48,706 | 17,512 |

This quantifies the two regimes: the selected worst cases have many more transformed-view damages than repairs; the selected best cases contain substantial recoverable information. These totals must not be generalized beyond the ten selected cases.

## Fusion implementation observations

- The maximum absolute difference between the saved raw sigmoid maps and their per-view min-max-normalized versions is only about `7.5e-9` across these ten cases. The sigmoid maps already span approximately 0 to 1, so min-max normalization is effectively a no-op here.
- Mean-probability fusion and majority voting are very close on these cases (largest absolute Dice difference about 1.18 pp). The sigmoid outputs are highly saturated, so the current equal-weight average behaves largely like a soft majority vote.
- H/V pairwise IoU is not a sufficient reliability signal: it is high in harmful cases (`208.png`: 0.924; `cju7ey...`: 0.955) and in helpful cases (`cju2y5...`: 0.960; `cju2uok...`: 0.929).
- Oracle headroom, repair/damage counts, and per-view Dice all require ground truth. They describe failure mechanisms but cannot be used directly as inference-time gates.

## Relation to the research objective

This case study establishes that the A6 checkpoint is orientation-sensitive on individual validation images, with both under-segmentation and over-segmentation failure modes. It does not establish why the model is orientation-sensitive, nor does it validate a new fusion method.

The result is consistent with the existing PraNet-V2 orientation-fragility evidence: the six-seed vanilla study recorded a larger average upside-down than left-right flip gap (+1.88 pp, 95% CI [+0.35,+3.41]). The feature-origin investigation found that most of the measured middle-stage asymmetry was already present in the ImageNet backbone. These prior findings provide context, not a causal explanation for each A6 case.

The current project handover says not to use test-time augmentation as the paper method. Accordingly, this export remains a diagnostic for the training-time flip/FCT research question; this case study does not propose selective test-time fusion.

## Next controlled step

Do not fit a gate or tune fusion weights on these ten selected extremes. The next useful comparison is a matched, all-162-image orientation diagnostic across the existing vanilla, plain-flip, and FCT checkpoints (using the project's pre-specified checkpoint/seed rules). Report per-view Dice, flip gap, and per-image change distributions by seed. This tests whether training-time flips change orientation sensitivity without changing the dataset or introducing test-time tricks.

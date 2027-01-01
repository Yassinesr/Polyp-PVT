---
type: note
description: "What this project's records say about test-time augmentation (averaging mirrored predictions): no reliable Dice gain; what was never measured."
---

# Test-time augmentation: what we already measured

**In the paper (1 Jan 2027).** Mean of three views (upright, left-right, upside-down) minus the upright view, Dice points, 162 validation images, six seeds, 95% t interval over seeds. Source: `evidence/logs/logs_measure_C.txt` (December diagnostics, C6).

```
networks trained with flips    per seed                                   mean
Polyp-PVT  PVT_FLIP1           -0.07 -0.17 +0.19 -0.27 -0.16 +0.21        -0.04 [-0.26, +0.17]
PraNet-V2  PRANETV2_FLIP1      +0.14 -0.18 -0.15 +0.67 -0.16 -0.02        +0.05 [-0.29, +0.39]
```

On the training images the same average gains +0.16 [+0.10, +0.22] and +0.18 [+0.12, +0.25]. Picking the right view at every pixel, with the label, would gain 2.1 and 2.7 points: the views do hold different information, and averaging does not get it out.

**Published, checked in the full texts (1 Jan 2027).**

- nnU-Net (Isensee et al. 2021, arXiv 1904.08128): "Test time augmentation by mirroring along all axes is applied." A default, in the methods.
- Jha et al. 2021 (arXiv 2107.12435), polyps, ResUNet++, left-right and upside-down flips averaged. Dice without and with: Kvasir-SEG .8119 to .8496, ClinicDB .9199 to .9020, ColonDB .8469 to .8474, ETIS .6364 to .6136, VideoClinicDB .8798 to .8125. Up on one, level on one, down on three. They read it as an improvement overall.
- Guo et al. 2020, polyps: averages 24 **rotated** copies, not mirrored ones, and reports a **gain**: median Dice 0.90 to 0.92. The paper had called these mirrored copies; corrected.
- Shanmugam et al., ICCV 2021: "common practice in image classification"; the net effect is nearly always positive, but a little over a third of the labels it changes (ImageNet, ResNet-18) become wrong. Not cited.
- No survey or count was found that shows it is common in segmentation, so the paper no longer says "common".

**Supporting, weaker.**

- An older boundary-refinement baseline (BACFR repository, ADDITIONS.md): four views +0.10 points, eight views +0.05. One run each, as far as recorded.
- Five single-seed PraNet-V2 networks, five test sets ([report](../reports/MULTIVIEW_FUSION_EXTERNAL_ANALYSIS_2026-12-11.md)): from -0.48 to +0.85 points. **Two of five point to a gain:** the reference network gains +0.85 [+0.03, +1.78] over all five sets (intervals over images, one seed).

**Do not use.** "Averaging cost one Polyp-PVT checkpoint 3.55 points" ([note](FCT_novelty_feature_level_consistency.md)) came from misaligned views: an error in the averaging, not a property of it.

**Limits.**

- Dice only. Averaging the four views of the mirror group makes the mask agree with itself by construction, so its orientation index would be 0. It cannot be said that it fails at agreement.
- Not measured: the official evaluator, equal-cost flips, FCT with averaging, PolypGen, inference time.
- The log does not say which epoch of each run was used (validation-selected, or best five-set as a fallback).

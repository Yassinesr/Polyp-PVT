# Matched PraNet-V2 validation orientation diagnostic — protocol (12 Dec 2026)

## Question

Do the existing training regimes change the accuracy and orientation sensitivity of PraNet-V2 on the locked 162-image `ValidationDataset`?

This is a diagnostic of **training-time augmentation**, not a proposal for test-time augmentation.

## Arms and pairing

| Arm | Existing recipe | Seeds |
|---|---|---|
| `PRANETV2_VANILLA` | No orientation augmentation | 1–6 |
| `PRANETV2_FLIP1` | Standard random upright / horizontal / vertical orientation, one ordinary batch per step | 1–6 |
| `PRANETV2_S3LMUP` | FCT: three supervised views plus label-directed consistency and lag-or-margin | 1–6 |

All comparisons are paired by seed. The existing experiments use the same six seed identifiers; this diagnostic does not train or select new arms.

## Checkpoint rule

Use the existing raw checkpoint:

`model_pth/<ARM>_s<SEED>/PolypPVT.pth`

This is the best five-benchmark-set checkpoint already used for the paper tables, following the supervisor's checkpoint rule. `PRANETV2_FLIP1` also saved EMA weights, but this protocol deliberately uses its **raw** `PolypPVT.pth`, not `PolypPVT_ema.pth`, so the evaluated weights are raw model state dictionaries in all three arms.

The five-set checkpoint-selection rule is retained for comparability. It is not a newly validation-selected checkpoint, and the fact that the existing checkpoint was selected on benchmark scores remains a limitation when interpreting the wider study. No checkpoint is selected on the 162 validation images.

## Dataset and inference

- Use only `dataset/ValidationDataset` (162 images).
- Verify exact image/mask names and SHA-256 hashes against `runs/external_generalization_s1/manifest.json`.
- Require the PraNet-V2 clone at the tested commit `ca08522ae77cbda6c5056609e7951b502dbb08f2`.
- Use the existing `test_dataset` resize and normalization at 352 × 352.
- For each image and checkpoint, infer upright, horizontal-flipped, and vertical-flipped inputs. Flip transformed logits back before scoring.
- Upsample logits to the original ground-truth mask dimensions using bilinear interpolation with `align_corners=False`.
- No training, benchmark-set inference, threshold sweep, data edits, or TTA method is included.

## Metrics

### Primary endpoints

1. **Mean raw H/V flip gap at 352 × 352.** Reproduce `flip_gap.py`: raw sigmoid masks with strict `> 0.5` threshold, flipped predictions mapped back to upright coordinates, and `1 - Dice` with the repository's `+1` smoothing. Lower means more self-consistency, not necessarily more accurate segmentation.
2. **Mean H/V accuracy delta (percentage points).** For each image, calculate per-view hard Dice after the same per-image min–max normalization and `0.5` threshold used by `probe_flip_robustness.py`. The endpoint is the mean of `(H Dice − upright Dice)` and `(V Dice − upright Dice)`. Higher is better.

### Secondary endpoints

- Upright, H-flip, and V-flip normalized hard Dice.
- Mean H/V Dice and the worse of H/V Dice per image.
- H and V accuracy deltas separately, plus the worse-view delta.
- Percentage of images where at least one transformed view loses at least 5, 10, or 20 Dice points relative to upright. These cutoffs are fixed in the script before inference.

The flip-gap and accuracy metrics are reported separately. A smaller flip gap without preserved or improved transformed-view Dice is consistency without demonstrated accuracy improvement.

## Statistical analysis

- The **seed** is the inferential unit (`n = 6`), not the individual image.
- Report mean and SD across seeds.
- For each paired arm comparison, report the 95% paired-t confidence interval and the exact 2n-split permutation p-value implemented by the repository's `seed_summary.py`, preserving the established project analysis convention.
- Report all six seeds. Do not treat 162 image rows × six seeds as 972 independent subjects.
- Per-image quantiles and large-loss rates describe this fixed validation set; no image-level independent confidence intervals are calculated.
- No multiplicity correction is applied to secondary diagnostic metrics.

## Grouping limitation

The locked manifest contains image/mask filenames and file hashes, but no patient or video identifier. Therefore, patient/video grouping cannot be verified from the manifest alone. The report must retain this limitation; it must not imply that all 162 images are independent subjects.

## Outputs

The local runner writes:

- `ARM/seed_N.json`: provenance, seed-level metrics, image-level metrics, and per-image distributions.
- `per_image_metrics.csv`: flat image-level table for later review.
- `summary.json`: all arm summaries and paired comparisons.
- `report.md`: concise diagnostic report.

The generated predictions and metrics stay local and are not committed automatically. No training is authorized by this protocol.
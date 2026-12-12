# A6 validation per-image failure analysis — 2026-12-12

**Status:** compact per-image measurements archived; prediction-level export prepared but not yet executed.  
**Model:** PraNet-V2 (Res2Net-50), A6, seed 1.  
**Checkpoint SHA-256:** `8ed8744972287cf7ad14fb89b7976380f8a7de215d774a7aea6684c6f7e70266`  
**Population:** 162 validation images.  
**Scope:** retrospective validation diagnostics only; no training, checkpoint selection, benchmark threshold tuning, or dataset modification.

## Source artifact

`research/measurements/A6_validation_per_image_2026-12-12.json` contains one compact numerical record per validation image. It has 23 scalar/string fields per row: image identifier, foreground area, soft and threshold-averaged metrics, upright and three-view summary Dice, disagreement, error rates, shared/recoverable error counts, and pixel count. It contains no source images, masks, logits, probability arrays, or dense prediction caches.

SHA-256: `6a96a9553c03690226f1f6c540eaeae83ee73dbd58a1c104bddec34218316acf`.

The per-image values reproduce the companion A6 validation summary when averaged across the 162 images. The upright fixed-threshold Dice agrees with the saved-map Dice at 0.5.

## Aggregate validation measurements

All values below are arithmetic means of the 162 per-image records. Dice and IoU are percentages; error rates and disagreement are percentages of their respective denominators.

| Metric | Mean |
|---|---:|
| Official threshold-averaged mDice | 91.4041% |
| Official threshold-averaged mIoU | 86.5092% |
| Soft Dice | 91.6652% |
| Upright normalized hard Dice at 0.5 | 91.7408% |
| Mean of the three individual-view Dice | 91.4774% |
| Mean per-image worst-view Dice | 90.0430% |
| Mean per-image best-view Dice | 93.0432% |
| Three-view mean-probability fusion Dice | 91.4888% |
| Pixel-oracle Dice | 94.0528% |
| Mean hard-mask disagreement | 1.2578% |
| Upright false-negative rate | 6.0287% |
| Upright false-positive rate | 1.1661% |
| Shared false-negative rate | 4.0618% |
| Recoverable false-negative rate | 1.9669% |
| Shared false-positive rate | 0.8702% |
| Recoverable false-positive rate | 0.2959% |

## Interpretation

1. On this validation population, simple three-view probability averaging is **0.2520 percentage points below** the upright prediction (91.4888% versus 91.7408%). The fact that individual views contain complementary predictions does not mean their unweighted average improves the final mask.
2. The pixel oracle is **2.3120 percentage points above** upright. This is a ground-truth-assisted upper bound, not an inference-time method or an achievable performance claim.
3. The average of individual-view Dice is also below upright. This does not identify which transformed view is responsible for each case; the compact records retain only best/worst view summaries, not the H-flip and V-flip masks separately.
4. The aggregate cannot establish whether failures arise from spatial displacement, boundary changes, probability calibration, or a specific orientation. Prediction-level inspection is required.

## Prepared diagnostic

`export_a6_failure_views.py` selects the five validation images with the most negative `mean_fusion - upright` delta and the five with the most positive delta. For those ten cases it exports the original RGB image, ground truth, upright/H-flip/V-flip probability maps and masks, mean-fusion mask, pixel-oracle mask, compressed numerical arrays, and a provenance manifest.

The exporter:

- checks the locked train/validation/benchmark manifests and A6 checkpoint provenance;
- checks the per-image JSON against the companion aggregate result;
- checks the selected images against the locked validation manifest;
- reproduces upright, fusion, and oracle metrics before writing each case;
- refuses to overwrite an existing output directory;
- does not train, edit the dataset, or alter existing checkpoints and audit artifacts.

Run from the repository root, after restoring the local dataset, A6 checkpoint, PraNet-V2 host and audit provenance files:

```bash
python export_a6_failure_views.py
```

Output directory: `runs/failure_views_A6_8ed874/`. The generated images and dense arrays are local diagnostic artifacts and must **not** be committed to GitHub.

## Limitations and next decision

- The 162-image validation set is development evidence; it is not an untouched confirmation cohort.
- The current analysis is image-level. Patient/video grouping has not been established, so no cluster-aware uncertainty is claimed.
- The exporter has passed Python syntax compilation only. It has not been executed end-to-end here because the local dataset, checkpoint, and PraNet-V2 clone are not available in this environment.
- Do not start new model training, promote a new FCT mechanism, or run another threshold sweep from these findings alone.
- Next: execute the exporter locally, inspect the ten cases, identify the actual orientation-level failure patterns, and verify sequence/patient grouping before designing another intervention.
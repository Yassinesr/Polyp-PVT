# FCT Mechanistic Diagnostics - Smoke Test Results

**Date:** 2026-12-07  
**Status:** Smoke test completed successfully, Measurement B bug identified  
**Data:** 100 training images, seed 1, PVT_FLIP1 and PRANETV2_FLIP1

---

## Pipeline Validation: ✅ SUCCESS

All components executed successfully:
1. ✓ Shared inference pipeline (3 orientations per image)
2. ✓ HDF5 storage and retrieval
3. ✓ Measurement A (reflection inconsistency)
4. ✓ Measurement B (numerical floor - has bug, see below)
5. ✓ Measurement C (error complementarity)

**Files generated:**
- `diag_predictions_smoke_pranetv2.h5` - 339 MB
- `diag_predictions_smoke_pvt.h5` - 347 MB
- `evidence/measurements/measurement_A_results.json` - 6.9 KB
- `evidence/measurements/measurement_B_results.json` - 2.8 KB
- `evidence/measurements/measurement_C_results.json` - 4.4 KB

---

## Measurement A: Reflection Inconsistency and Calibration

### A1: Hard-Mask Flip Gap (Training Data)

**PraNet-V2 (PRANETV2_FLIP1_s1):**
- Horizontal flip gap: 1.414% ± 0.835%
- Vertical flip gap: 1.418% ± 0.837%
- Very low disagreement on training data (well-learned)

**Polyp-PVT (PVT_FLIP1_s1):**
- Horizontal flip gap: 1.307% ± 0.635%
- Vertical flip gap: 1.393% ± 0.912%
- Slightly lower than PraNet-V2

### A2: Threshold-Dependent Disagreement

**PraNet-V2 horizontal flip gap across thresholds:**
- 0.3: 1.400% ± 0.818%
- 0.4: 1.401% ± 0.813%
- 0.5: 1.414% ± 0.835%
- 0.6: 1.430% ± 0.846%
- 0.7: 1.425% ± 0.836%

**Interpretation:** Disagreement is consistent across thresholds (not concentrated at 0.5), suggesting it's not primarily a threshold artifact.

### A4: Soft Disagreement Metrics

**PraNet-V2:**

| Metric | Horizontal | Vertical |
|--------|-----------|----------|
| MAE (probability) | 0.00250 ± 0.00145 | 0.00245 ± 0.00134 |
| MSE | 0.00136 ± 0.00085 | 0.00133 ± 0.00082 |
| Soft Dice gap | 1.692% ± 0.854% | 1.689% ± 0.865% |
| Logit L2 | 3.455 ± 1.731 | 3.973 ± 2.009 |
| JS divergence | NaN (numerical issues) | NaN |

**Polyp-PVT:** Similar values, slightly lower

**Interpretation:** Small soft disagreements, consistent with hard disagreements.

### A5: Calibration Analysis

**PraNet-V2:**
- Disagreement reduction after min-max normalization: **0.0%** (H and V)
- Spearman correlation I-H: 0.7977
- Spearman correlation I-V: 0.8007
- AUROC (foreground prediction): ~0.9997 (I, H, V all nearly identical)
- Average Precision: ~0.9970 (I, H, V)

**Polyp-PVT:** Similar values

**KEY FINDING:** Zero reduction under normalization indicates disagreement is **genuine spatial geometry differences**, not calibration/confidence differences (rejects Case A: "mostly calibration").

**High rank correlation (0.80) but zero normalization benefit** suggests monotonic agreement but different absolute values - likely small spatial shifts rather than confidence rescaling.

---

## Measurement B: Numerical Floor and Spatial Instability

### B1: Identity Control ✅
- MAE: 0.0 (exact)
- Max difference: 0.0
- **Pipeline is numerically exact**

### B2: Round-Trip Control ✅
- Horizontal: 0.0 difference
- Vertical: 0.0 difference
- **Flip transformations are exact**

### B3: Translation Sensitivity ⚠️ **BUG IDENTIFIED**

**Reported values:**
- MAE horizontal: **0.0** ← INCORRECT
- MAE vertical: **0.0** ← INCORRECT
- Hard disagreement: 0.0
- Dice degradation H: 0.49% (PraNet), 0.75% (PVT)
- Dice degradation V: 0.29% (PraNet), 0.45% (PVT)

**Problem:** Translation MAE = 0.0 means comparing identical pixels. 

**Bug location:** `measure_B.py` lines comparing:
```python
mae_h = np.abs(prob_I[:, :-1] - prob_I_shifted_h[:, 1:]).mean()
```

This compares `prob_I[:, :-1]` (original cols 0-350) with `prob_I_shifted_h[:, 1:]` (which IS `prob_I[:, :-1]` by construction) → always identical → MAE = 0.

**Fix needed:** Compare `prob_I[:, 1:]` with `prob_I_shifted_h[:, 1:]` (original cols 1-351 vs shifted cols 1-351).

### B5: Reflection vs Translation ❌ INVALID

- Reported ratio: **~25 million × ** (meaningless due to division by zero)
- Cannot evaluate until B3 is fixed

**Action required:** Fix translation sensitivity calculation before full run.

---

## Measurement C: Cross-View Error Complementarity

### C1: Pixelwise Correctness Patterns

**PraNet-V2:**
- Both views correct (I & H): **99.44%** of pixels
- Complementary errors (one right, one wrong): 0.25%
- Both wrong: 0.32%
- All 3 views correct: 99.36%
- All 3 views wrong: 0.26%

**Polyp-PVT:** Similar (99.55% both correct)

**Interpretation:** Overwhelming agreement. Very little complementary information - **strongly suggests Case C: predominantly shared errors**.

### C2: Shared vs Specific Errors

**PraNet-V2:**
- Shared false negatives (all views miss): 54.8% of I's FNs
- Shared false positives (all views wrong): 60.8% of I's FPs
- **Correctable errors** (I wrong, H or V correct):
  - False negatives: 45.2% correctable
  - False positives: 39.2% correctable
  - **Total: 40.1% of I's errors correctable**

**Polyp-PVT:**
- Shared FN: 51.3%
- Shared FP: 38.0%
- **Correctable total: 52.8%**

**Interpretation:** 40-53% of errors could theoretically be corrected using other views. This is moderate complementarity - **not negligible** but not dominant either.

### C3: Best Whole-View Oracle

**PraNet-V2:**
- Original Dice (I): 0.9748
- Best view Dice: 0.9773
- **Oracle improvement: +0.25% ± 0.39%**

**Polyp-PVT:**
- Original Dice: 0.9815
- Best view Dice: 0.9842
- **Oracle improvement: +0.27% ± 0.36%**

**Interpretation:** Selecting the best complete view per image gives tiny improvement (~0.26%). This is the **whole-view oracle ceiling**.

### C4: Pixelwise Hard Oracle ⚠️ **MEASUREMENT ERROR**

**Reported values:**
- PraNet-V2: Original 0.9748 → Oracle **0.1831** (improvement: **-79.2%**)
- Polyp-PVT: Original 0.9815 → Oracle **0.1823** (improvement: **-79.9%**)

**Problem:** Oracle is WORSE than original by 79%. This is impossible - oracle selects correct pixel whenever any view is correct, so it should always be ≥ original.

**Bug location:** Likely the oracle mask construction in `measure_C.py`:
```python
oracle_mask = correct_I | correct_H | correct_V
```

This creates a boolean mask where True = at least one correct. But `correct_I` might be comparing predictions wrong. Need to verify: `correct_I = (mask_I == gt)`.

**Fix needed:** Debug oracle mask construction.

### C5: Pixelwise Soft Oracle

**PraNet-V2:**
- BCE improvement: 0.0094 (oracle better by this margin)
- Soft Dice improvement: +1.00%
- Hard Dice improvement: +0.99%

**Polyp-PVT:**
- BCE improvement: 0.0113
- Soft Dice improvement: +1.00%
- Hard Dice improvement: +1.00%

**Interpretation:** Selecting probability closest to GT per pixel gives **~1.0% Dice improvement**. This is more reasonable than C4 and suggests moderate complementary information at the probability level.

### C6: Fusion Baselines (Label-Free)

**PraNet-V2:**
- Original Dice: 0.9748
- Mean fusion: 0.9758 (**+0.10%**)
- Median fusion: 0.9757 (+0.09%)
- Majority vote: 0.9757 (+0.09%)

**Polyp-PVT:**
- Original Dice: 0.9815
- Mean fusion: 0.9838 (**+0.23%**)
- Median fusion: 0.9837 (+0.22%)
- Majority vote: 0.9837 (+0.22%)

**KEY FINDING:** Simple mean probability fusion (no labels needed) gives only **+0.10-0.23% Dice** improvement. This is **tiny** and suggests:
- Cross-view fusion at inference provides minimal benefit
- Consistency training during training is unlikely to provide more benefit than these label-free fusion results
- **Strongly supports Case C: predominantly shared errors**

---

## Summary of Findings

### What Works ✅

1. **Pipeline is correct:**
   - Identity control exact (0.0)
   - Round-trip exact (0.0)
   - Inference numerically stable

2. **Flip gap is real geometry, not calibration:**
   - 0% reduction under normalization
   - Rejects Case A (calibration-dominant)

3. **Minimal complementary information:**
   - 99.4% pixel agreement across views
   - Mean fusion: only +0.1-0.2% Dice
   - Best view oracle: only +0.26% Dice
   - **Supports Case C: predominantly shared errors**

### Bugs to Fix Before Full Run ⚠️

1. **Measurement B3: Translation sensitivity**
   - Currently reports MAE = 0.0 (incorrect)
   - Fix: Compare correct pixel regions

2. **Measurement C4: Pixelwise hard oracle**
   - Currently reports -79% (impossible)
   - Fix: Debug oracle mask construction

### Training Data Caveat

All measurements on **training data** where models perform very well (97-98% Dice). Test set results may differ significantly. Full run will include test sets.

---

## Decision Framework Application (Preliminary)

**Based on smoke test evidence:**

**Case C (Predominantly Shared Errors) is most likely:**
- 99.4% pixel agreement across views
- Only 40-53% of errors correctable by other views
- Fusion gives +0.1-0.2% (essentially noise)
- Best view oracle ceiling is only +0.26%

**Implications:**
- Prediction-level cross-view consistency unlikely to address dominant failures
- Need to investigate the shared failure mechanism itself
- MaxUp-style worst-view training may not help (views make same errors)
- Alternative: Focus on the errors all views make (shared hard examples)

**NOT Case A (Calibration):**
- 0% disagreement reduction under normalization
- Disagreement is genuine spatial geometry

**NOT Case B (Substantial Complementary):**
- Fusion benefit too small (+0.1-0.2%)
- Overwhelming pixel agreement (99.4%)

---

## Recommended Actions

### Before Full Run

1. **Fix Measurement B3** - Translation sensitivity calculation
2. **Fix Measurement C4** - Pixelwise oracle construction
3. **Verify** - Run smoke test again, confirm fixes

### Full Run Parameters

Once fixes verified:
```bash
./run_diagnostics.sh  # No "smoke" argument
```

**What it will process:**
- Seeds: 1-6 (all)
- Networks: PVT_FLIP1, PRANETV2_FLIP1
- Images: ~1,288 training + ~1,500 test (5 sets) = ~2,800 per seed
- Total: 6 seeds × 2 networks × 2,800 images × 3 orientations = ~100k forward passes
- Time: 1.5-2.5 hours (parallel GPUs)
- Storage: ~4-6 GB HDF5 files

### Expected Information Gain

With full data (including test sets):
- Confirm Case C on out-of-distribution data
- Measure flip gap on test sets (compare to existing flip_gap.py results)
- Stratify by lesion size, boundary proximity
- Cross-seed variability (measurement B4 needs implementation)
- Test/train generalization patterns

---

## All Numerical Results for External Analysis

### File Metadata
- PraNet-V2: `diag_predictions_smoke_pranetv2.h5` (339 MB)
- Polyp-PVT: `diag_predictions_smoke_pvt.h5` (347 MB)
- Sample size: 100 training images per network
- Seed: 1
- Checkpoint: validation-selected (last.pth)

### Measurement A Complete Numbers

| Metric | PraNet H | PraNet V | PVT H | PVT V |
|--------|----------|----------|-------|-------|
| Hard gap (%) | 1.414±0.835 | 1.418±0.837 | 1.307±0.635 | 1.393±0.912 |
| MAE | 0.00250±0.00145 | 0.00245±0.00134 | 0.00245±0.00133 | 0.00230±0.00125 |
| Soft Dice gap (%) | 1.692±0.854 | 1.689±0.865 | 1.656±0.754 | 1.682±0.887 |
| Spearman ρ | 0.7977 | 0.8007 | 0.7991 | 0.8028 |
| AUROC | 0.99964 | 0.99966 | 0.99970 | 0.99968 |
| Norm reduction | 0.0% | 0.0% | 0.0% | 0.0% |

### Measurement C Complete Numbers

| Metric | PraNet-V2 | Polyp-PVT |
|--------|-----------|-----------|
| Original Dice | 0.9748 | 0.9815 |
| Both views correct | 99.44% | 99.55% |
| Complementary errors | 0.25% | 0.24% |
| Correctable errors | 40.1% | 52.8% |
| Best view oracle | +0.25% | +0.27% |
| Soft oracle (C5) | +0.99% | +1.00% |
| Mean fusion | +0.10% | +0.23% |
| Median fusion | +0.09% | +0.22% |

**Status:** Ready for fixes and full run.

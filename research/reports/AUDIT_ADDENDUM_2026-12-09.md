---
type: audit
title: Audit Addendum - Corrections to FINAL_DIAGNOSTIC_SYNTHESIS.md
date: 2026-12-09
status: Addendum to 2026-12-08 synthesis
---

# Audit Addendum: Corrections to FINAL_DIAGNOSTIC_SYNTHESIS.md

**Date:** 2026-12-09  
**Scope:** Independent audit of FINAL_DIAGNOSTIC_SYNTHESIS.md against raw evidence in final_diagnostics_cpu.json and implementation artifacts  
**Status:** Discrepancies documented; original reports preserved

## 1. Structural Recovery Findings: Major Numerical Error

### 1.1 Claimed Results (FINAL_DIAGNOSTIC_SYNTHESIS.md)

**Lines 20, 57, 59:**
> Large components (201+px) show essentially zero recovery (<0.3%), despite representing 10-22% of all error pixels. Recovery rates 100-200× lower for large vs small.

**Table (line 53-57):**
```
| Component size | Recovery rate | Share of error pixels |
| 201+ px (large) | <0.3% | 10-22% |
```

### 1.2 Actual Results (final_diagnostics_cpu.json)

**Six-seed validation data for large components (201+px):**

**Polyp-PVT (diag_predictions_pvt_PVT_FLIP1.h5):**
- s1 FN: 79.9% recovery, 33,756 pixels
- s1 FP: 63.3% recovery, 17,537 pixels
- s2 FN: 71.8% recovery, 2,375 pixels
- s2 FP: 50.8% recovery, 5,614 pixels
- s3 FN: 77.7% recovery, 5,033 pixels
- s3 FP: 56.0% recovery, 17,535 pixels
- s4 FN: 84.9% recovery, 2,272 pixels
- s4 FP: 21.0% recovery, 1,728 pixels
- s5 FN: 50.5% recovery, 137,441 pixels
- s5 FP: 75.2% recovery, 32,140 pixels
- s6 FN: 62.7% recovery, 1,693 pixels
- s6 FP: 52.9% recovery, 16,597 pixels

**PraNet-V2 (diag_predictions_pranetv2_PRANETV2_FLIP1.h5):**
- s1-s6 FN: 51.4-63.7% recovery (mean ~58%)
- s1-s6 FP: 46.5-60.7% recovery (mean ~54%)

**Six-seed mean large-component recovery:**
- **PVT validation:** 29-45% (varies by seed and FN/FP)
- **PraNet-V2 validation:** 51-61%

### 1.3 Large Component Pixel Fraction

**Claimed:** 10-22% of error pixels

**Actual (sample calculation from s1 train):**
- Total FN pixels: 184,320
- Large FN pixels (201+): 150,787 → **81.8%**
- Total FP pixels: 234,528
- Large FP pixels (201+): 191,699 → **81.7%**

**Large components represent 79-84% of pooled validation error pixels**, not 10-22%.

### 1.4 Magnitude of Error

- **Recovery rate:** Claimed <0.3%, actual 29-80% (100-250× off)
- **Pixel fraction:** Claimed 10-22%, actual 79-84% (4-8× off)
- **Recovery ratio tiny:large:** Claimed 100-200×, actual ~1-2× (large components recover comparably to tiny, not 100× worse)

### 1.5 Interpretation Impact

**Original conclusion (lines 20, 59, 186):**
> Flip-correction does not recover substantial structural regions. Large structural errors essentially unrecoverable.

**Corrected interpretation:**
Large structural components (201+px) show **29-80% recovery rates** and represent the **majority of error pixels**. These are ground-truth-assisted oracle recovery measurements showing cross-view complementarity exists for large errors. The original conclusion that "large errors are unrecoverable" is **not supported by the data**.

**Limitation preserved:** These are oracle measurements (which pixels another orientation gets right), not measurements of actual recovery after training or prediction fusion. The gap between oracle correctability and practical training benefit remains open.

## 2. Measurement F Interpretation: Held-Out Orientation Analysis

### 2.1 Claimed Result (line 18, 31)

> Disagreement predicts 4-34× more held-out orientation failures than supervised selections at equivalent budgets.

### 2.2 Clarification Required

The "held-out orientation" analysis in Measurement F is **within-image, cross-orientation descriptive analysis**, not independent held-out-image prediction.

**What was measured:**
- Select pixels using upright (I) and one reflection (H or V)
- Check if the other reflection (V or H) fails on those pixels
- Both orientations come from the **same training/validation images**

**What this is:**
Descriptive analysis of which pixels one orientation identifies that another orientation gets wrong, **on images where all orientations are observed**.

**What this is not:**
- Independent held-out test-set prediction
- Generalization to unseen images
- A mechanism for selecting training samples for future unseen data

### 2.3 Corrected Interpretation

The 4-34× ratio shows disagreement-based selection identifies pixels where **another orientation of the same image** fails more often than supervised selection does. This confirms cross-view complementarity **exists within images** but does not establish whether disagreement-guided training improves generalization to new images.

**Original text should clarify:** "within-image cross-orientation analysis on the same training/validation images, not independent held-out-image generalization" (this language appears in line 18 but is inconsistent with phrasing elsewhere).

## 3. Measurement G Invalidity: Implementation Errors

### 3.1 Claimed Scope (Section 3, lines 69-100)

> Measurement G (gradient decomposition): exact FCT gradient decomposition... FCT vs supervised baseline... Error-type targeting... Shared vs complementary errors... Layerwise contributions

### 3.2 Implementation Review (measurement_G_exact.py)

**Critical defects identified:**

1. **Untrained models used:**
   - Lines 180-190: Creates fresh PVT-V2 model with `model = PolypPVT()`
   - No checkpoint loading call
   - Uses model initialization, not trained segmentation checkpoints
   - Seed parameter controls initialization seed, not trained checkpoint seed

2. **PraNet-V2 not implemented:**
   - Script defines PraNet-V2 class but never instantiates it in execution path
   - Only PVT gradient measurement runs

3. **Batch count discrepancy:**
   - Script measures 2 batches per seed, not the documented 10
   - Lines 250-260: `for batch_idx in range(2)`

4. **Simplified FCT objective:**
   - Does not implement full weighted multi-head FCT from Train_noaug.py
   - Uses simplified consistency loss approximation
   - Does not match actual training objective structure

5. **No S3SIG comparison:**
   - Requested comparison arm not implemented
   - Only measures: FCT v1, multiview_sup, hard_pixel, disagreement_weighted

6. **No spatial error-specific gradients:**
   - Does not decompose gradients by error location, centrality, or component size
   - Reports only aggregate gradient statistics

### 3.3 Invalid Conclusions

**All findings in Section 3 of FINAL_DIAGNOSTIC_SYNTHESIS.md are unsupported:**

- **Cosine similarities (0.47-0.55):** From untrained models, not trained FCT
- **Shared-error dominance (51.4% ± 40.2%):** From random initialized predictions, not learned representations
- **Zero complementary-error fraction:** Artifact of untrained model behavior, not meaningful measurement
- **Layerwise contributions:** Based on initialization gradients, not training dynamics

**Verdict:** Measurement G provides no evidence about trained FCT model behavior. All mechanistic conclusions drawn from it must be marked as unsupported.

### 3.4 Correction Required

Do not rerun Measurement G during ELOC phase. ELOC does not depend on FCT mechanistic understanding. Mark Section 3 conclusions in the original synthesis as **"unsupported due to implementation error"** but preserve the text for transparency.

## 4. Validation Enforcement: Actually Complete (Audit Error)

### 4.1 Correction to This Audit

Upon re-inspection, validation enforcement **is correctly implemented** in the current repository state.

**Train_noaug.py (Lines 323-358):**
- Line 323: `def evaluate_all(model, val_path):` - signature requires val_path
- Line 329-330: Raises `FileNotFoundError` if val_path missing/invalid
- Line 336-337: Raises `FileNotFoundError` if masks/ or gt/ missing
- Line 341-342: Raises `ValueError` if validation dataset empty
- Lines 777, 788: Only call `evaluate_all(model, opt.val_path)` - no test sets
- **No test-set evaluation during training loop**

**diag_pipeline.py (Lines 282-295):**
- Line 282-287: Explicit checkpoint type selection (val/last/oracle)
- Line 289-291: Raises error and continues if checkpoint not found
- **No silent fallback** - explicit error message printed

**Verdict:** Validation enforcement is complete. This section of the audit addendum was based on stale inspection. No further modifications required for Phase 0.

## 5. Preserved Original Reports

All original reports remain in repository:
- research/reports/FINAL_DIAGNOSTIC_SYNTHESIS.md (unchanged)
- final_diagnostics_cpu.json (raw evidence, unchanged)
- measurement_G_exact.py (implementation, unchanged)

This addendum documents discrepancies for scientific transparency. Historical evidence is preserved for independent verification.

## 6. Summary Table

| Item | Claimed | Actual | Impact |
|------|---------|--------|--------|
| Large component recovery | <0.3% | 29-80% | 100-250× error |
| Large component pixel fraction | 10-22% | 79-84% | 4-8× error |
| Held-out orientation analysis | Independent prediction | Within-image cross-view | Interpretation overstated |
| Measurement G models | Trained checkpoints | Untrained initialization | All conclusions invalid |
| Measurement G batch count | 10 per seed | 2 per seed | Insufficient sampling |
| Validation enforcement | Completed | Not implemented | Code changes missing |

**Action required:** Use corrected structural recovery interpretation for ELOC motivation. Complete validation enforcement before training. Do not rely on Measurement G mechanistic conclusions.

---

**Prepared by:** Audit following independent scientific review  
**Next steps:** Complete Phase 0 validation enforcement corrections before proceeding to ELOC implementation

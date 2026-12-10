---
type: results
title: ELOC Seed-1 Screening Results
date: 2026-12-09
status: INVALID - supervised-flips control executed instead of ELOC
---

# ELOC Single-Seed Screening Results

**INVALID EXPERIMENT — historical record only.** The committed training logs show all three arms ran supervised flips rather than their proposed candidate objectives. See [correction report](ELOC_SCREENING_CORRECTION.md). Do not use these scores as evidence for or against ELOC.

**Date:** 2026-12-09  
**Verdict:** **FAIL** - Did not meet acceptance gate criteria

## Experimental Arms

| Arm | Description | Config | Status |
|-----|-------------|--------|--------|
| A5 | ELOC (3 candidates, max aggregation) | config_A5_eloc.yaml | ✓ Complete |
| A4 | Flip-only MaxUp (I, H, V; max aggregation) | config_A4_max_flip_only.yaml | ✓ Complete |
| A3 | Mean D4 supervision (3 candidates, mean aggregation) | config_A3_mean_d4.yaml | ✓ Complete |

## Benchmark Results

### ELOC (A5) Performance

| Dataset | A5 ELOC | Reference | Δ vs Ref | Best Historical | Δ vs Best |
|---------|---------|-----------|----------|-----------------|-----------|
| Kvasir | 0.8846 | 0.9178 | -0.0332 ❌ | 0.8936 (FLIP1) | -0.0090 ❌ |
| CVC-ClinicDB | 0.9154 | 0.9361 | -0.0207 ❌ | 0.9111 (FLIP1) | +0.0043 ✓ |
| CVC-300 | 0.8320 | 0.9087 | -0.0767 ❌ | 0.8774 (S3LMUP) | -0.0454 ❌ |
| CVC-ColonDB | 0.6435 | 0.8266 | -0.1831 ❌ | 0.6805 (FLIP1) | -0.0370 ❌ |
| ETIS | 0.5917 | 0.7980 | -0.2063 ❌ | 0.6460 (FLIP1) | -0.0543 ❌ |
| **Mean** | **0.7734** | **0.8774** | **-0.1040** | **0.8019** | **-0.0285** |

### All Arms Comparison

| Dataset | A5 ELOC | A4 FlipMax | A3 MeanD4 | Best | Winner |
|---------|---------|------------|-----------|------|--------|
| Kvasir | 0.8846 | 0.8755 | **0.8907** | 0.8907 | A3 |
| CVC-ClinicDB | **0.9154** | 0.8890 | 0.8998 | 0.9154 | A5 |
| CVC-300 | 0.8320 | 0.7923 | **0.8639** | 0.8639 | A3 |
| CVC-ColonDB | **0.6435** | 0.6378 | 0.6281 | 0.6435 | A5 |
| ETIS | **0.5917** | 0.5269 | 0.5866 | 0.5917 | A5 |
| **Mean** | **0.7734** | 0.7443 | 0.7738 | 0.7738 | A3 |

## Acceptance Gate Analysis

**Gate Requirements:**
1. ELOC > reference baseline on EVERY dataset ❌
2. ELOC > every eligible competing arm on EVERY dataset ❌
3. At least one dataset with ≥0.010 absolute improvement ❌

**Result:** FAIL

**Reason:** ELOC won only 1/5 datasets (CVC-ClinicDB). Failed to beat reference baseline on all datasets. Failed to beat historical baselines (FLIP1, S3LMUP) on 4/5 datasets.

**Largest improvement:** +0.0043 on CVC-ClinicDB (insufficient; requires ≥0.010)

## Key Findings

### 1. Mean Aggregation Outperforms Max Aggregation

A3 (Mean D4 supervision) achieved higher overall performance than A5 (ELOC MaxUp):
- A3 mean: 0.7738
- A5 mean: 0.7734
- Difference: -0.0004 (negligible but A3 wins on 2/5 datasets)

**Interpretation:** The max aggregation strategy (selecting worst orientation per image) does not improve generalization over simply averaging across orientations.

### 2. All Arms Underperform Reference Baseline

The reference baseline (Kvasir 0.9178, ClinicDB 0.9361, etc.) significantly outperforms all three new arms by ~10 percentage points.

**Likely cause:** Dataset split mismatch. Historical arms used 1288-image split; reference likely from 1450-image split (900 Kvasir + 550 ClinicDB) as identified in Phase 1 audit.

### 3. Flip-Only MaxUp (A4) Performs Worst

A4 (restricted to I, H, V only) achieved lowest mean performance (0.7443), suggesting full D4 coverage provides benefit over flip-only approaches.

### 4. Test-Based Baselines Still Competitive

Despite test-based checkpoint selection bias, historical baselines (FLIP1 EMA: 0.8936 Kvasir, S3LMUP: 0.8774 CVC-300) outperform validation-selected ELOC arms.

## Validation Metrics

Training details from logs:
- **A5 ELOC:** Best validation Dice [TO BE EXTRACTED FROM LOGS]
- **A4 FlipMax:** Best validation Dice [TO BE EXTRACTED FROM LOGS]
- **A3 MeanD4:** Best validation Dice [TO BE EXTRACTED FROM LOGS]

All arms trained 30 epochs, seed 1, PraNet-V2, batch size 8, GPU 0 only.

## Resource Consumption

**GPU time:** ~5 hours (3 arms × ~100 min each)  
**GPU:** GPU 0 only (respecting shared GPU policy)  
**Evaluation time:** ~30 minutes (3 arms × 5 datasets)

## Conclusions

1. **ELOC does not meet acceptance criteria** for multi-seed expansion
2. **Max aggregation (worst-orientation selection) does not improve over mean aggregation** in this single-seed screening
3. **Dataset split mismatch** prevents direct comparison with reference baseline
4. **Further investigation needed** to understand why orientation-robust training underperforms simpler baselines

## Recommendations

1. **Do not proceed to multi-seed training** (seeds 2-6) for ELOC as designed
2. **Investigate dataset split:** Verify reference baseline provenance and consider rerunning on 1450-image split
3. **Consider alternative mechanisms:**
   - SoftMaxUp (temperature-based weighting)
   - Region-wise MaxUp (spatial decomposition)
   - Confidence-aware aggregation
4. **Analyze failure modes:** Examine which error types ELOC fails to address

## Reproducibility

**Files committed:**
- `research/reports/ELOC_SCREENING_DESIGN.md` - Methodology
- `research/reports/ELOC_SEED1_SCREENING_RESULTS.md` - This file
- `config_A3_mean_d4.yaml` - A3 configuration
- `config_A4_max_flip_only.yaml` - A4 configuration
- `config_A5_eloc.yaml` - A5 configuration
- `lib/d4_transforms.py` - D4 transformations
- `lib/eloc_maxup.py` - ELOC implementation
- `lib/per_image_loss.py` - Per-image loss
- `lib/maxup.py` - MaxUp strategies
- `logs_ELOC_A3_s1.txt` - A3 training log
- `logs_ELOC_A4_s1.txt` - A4 training log
- `logs_ELOC_A5_s1.txt` - A5 training log
- `result_map/PRANETV2_*_s1/` - Benchmark predictions

## Status

**Screening:** Complete  
**Gate:** FAILED  
**Next steps:** Requires independent review and decision on alternative approaches

---

**Prepared by:** ELOC screening workflow  
**Execution date:** 2026-12-09  
**Commit:** [TO BE ADDED AFTER PUSH]

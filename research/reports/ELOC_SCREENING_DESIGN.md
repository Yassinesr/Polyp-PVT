---
type: design
title: ELOC Seed-1 Screening Design
date: 2026-12-09
status: Implementation ready, awaiting execution
---

# ELOC Single-Seed Experimental Screening Design

**Date:** 2026-12-09  
**Scope:** PraNet-V2 seed 1 only, 30 epochs initial screening  
**Objective:** Does ELOC outperform ordinary augmentation, multi-view supervised learning, and FCT on all five polyp segmentation datasets with ≥1 percentage point improvement on at least one dataset?

## 1. Method Summary

### 1.1 ELOC (Error-Level Orientation Consistency)

MaxUp-based orientation-robust supervised training. Minimizes the maximum per-image supervised segmentation loss across D4 orientations.

**Mathematical formulation:**
```
L_ELOC = (1/B) × sum_i max_T e(i,T)

where:
- e(i,T) = supervised loss for image i under transformation T
- Maximum is per-image BEFORE batch averaging
- T ∈ D4 = {I, R, R², R³, H, HR, HR², HR³}
```

**Key properties:**
- For K orientations: `max(e) = mean(e) + [max(e) - mean(e)]`
- Excess worst-orientation error drives optimization
- No explicit consistency coefficient required
- Does not mathematically guarantee equivariance

### 1.2 D4 Dihedral Group Transformations

Eight unique orientation-preserving transformations:
- **Identity (I):** No transformation
- **Rotations:** R (90° CCW), R² (180°), R³ (270° CCW)
- **Reflections:** H (horizontal flip), HR, HR², HR³

**Implementation:** Exact tensor permutations using `torch.rot90` and `torch.flip`. No interpolation, cropping, or padding required for square inputs.

**Verification status:** ✓ All 8 transformations unique, inverses correct (lib/d4_transforms.py)

### 1.3 Candidate Sampling

**Initial screening configuration:** 3 candidates per image
- Always include identity (I)
- Sample 2 additional from {R, R², R³, H, HR, HR², HR³}
- Deterministic per-image seeding for reproducibility
- Identical candidate sequences for A3 and A5 (fair comparison)

### 1.4 MaxUp Execution Strategies

**Option A: Exact Graph-Based Selection**
1. Compute all candidates with gradients enabled
2. Calculate per-image candidate loss matrix
3. Take maximum independently per image
4. Average selected losses and backpropagate

**Advantages:** Mathematically exact  
**Disadvantages:** Higher memory (all activation graphs retained)

**Option B: No-Gradient Scoring + Selected Recompute**
1. Score candidates without gradients (model.eval(), frozen BatchNorm)
2. Select highest-loss orientation per image
3. Assemble selected batch
4. Recompute with gradients and backpropagate

**Advantages:** Lower activation memory  
**Disadvantages:** Approximate if BatchNorm running stats change between scoring and training

**Recommendation:** Use Option A (exact) if memory permits. Fall back to Option B if OOM.

## 2. Experimental Arms

All arms use **PraNet-V2, seed 1, 30 epochs, GPU 0 only**.

| Arm | Description | Candidates | Aggregation | Objective |
|-----|-------------|-----------|-------------|-----------|
| **A3** | Mean D4 supervision | 3 (I + 2 random) | mean | `(1/B) × sum_i mean_T e(i,T)` |
| **A4** | Flip-only MaxUp | 3 (I, H, V) | max | `(1/B) × sum_i max_T e(i,T)` |
| **A5** | ELOC | 3 (I + 2 random) | max | `(1/B) × sum_i max_T e(i,T)` |

**A3 vs A5 comparison:** Isolates mean vs max aggregation (identical candidate sampling)  
**A4 vs A5 comparison:** Isolates 3-flip subset vs full D4 sampling

### 2.1 Historical Comparison Arms

| Arm | Description | Epochs | Checkpoint Selection | Reuse Eligibility |
|-----|-------------|--------|---------------------|-------------------|
| VANILLA | Baseline PraNet-V2 | 30 | Test-selected | Ineligible (test contamination) |
| S3 | Three-view supervised | 30 | Test-selected | Ineligible |
| S3LMUP | FCT | 30 | Test-selected | Ineligible |
| FLIP1 | Single random flip | 30 | Unknown provenance | Requires verification |
| FLIP3 | Compute-matched random flip | 88 | Unknown provenance | Valid if validation-selected |

**Discovery:** No historical PraNet-V2 seed-1 arm matches the reference baseline (Kvasir: 0.9178, ClinicDB: 0.9361). Best available is FLIP1 EMA (Kvasir: 0.8936, ClinicDB: 0.9111).

**Action required:** Verify checkpoint provenance for all historical arms. Rerun any test-contaminated baselines with validation-based selection.

## 3. Training Configuration

**Matched across all arms:**
- Seed: 1
- Batch size: 8
- Resolution: 352×352
- Optimizer: Adam
- Learning rate: 0.0001 (constant)
- AMP: Enabled
- Multi-scale: Enabled (stock [0.75, 1, 1.25])
- Drop path: 0.1
- Dataset: TrainDataset (1288 images), ValidationDataset (162 images)
- Checkpoint selection: Validation Dice (ordinary, untransformed)

**Varies by arm:**
- Number of forward passes per batch
- Number of candidate orientations
- Aggregation method (mean vs max)

**Estimated compute:**
- A3: ~100 minutes (3 candidates × 30 epochs)
- A4: ~100 minutes (3 candidates × 30 epochs)
- A5: ~100 minutes (3 candidates × 30 epochs)
- **Total new training:** ~300 minutes (~5 hours)

## 4. Validation Metrics

### 4.1 Primary Selection Metric
**Ordinary untransformed ValidationDataset mean Dice** - used for checkpoint selection only.

### 4.2 Secondary Validation Metrics (Post-Selection)

For the frozen selected checkpoint, evaluate all 8 D4 orientations:
- Ordinary validation Dice (untransformed)
- Ordinary validation mIoU
- Mean Dice across orientations
- Worst-orientation Dice (worst aggregate across dataset)
- Mean per-image worst-orientation Dice
- Orientation Dice range
- Worst-orientation supervised loss
- Mean orientation supervised loss
- Worst-orientation excess loss

### 4.3 Orientation Selection Frequencies (Training Diagnostic)

Record during training:
- Frequency of each D4 orientation selected
- Frequency of identity selection
- Distribution of candidate loss differences
- Whether selection collapsed to one orientation

## 5. Benchmark Evaluation

**Datasets:** Kvasir, CVC-ClinicDB, CVC-ColonDB, CVC-300, ETIS  
**Protocol:** Single-view inference (no test-time augmentation)  
**Metrics:** Dice and mIoU per dataset  
**Timing:** Only after all configurations and validation-selected checkpoints frozen

## 6. Acceptance Gate

ELOC (A5) must satisfy **ALL** of the following:

1. **Exceed reference baseline on EVERY dataset**
   - Kvasir > 0.9178
   - CVC-ClinicDB > 0.9361
   - CVC-300 > 0.9087
   - CVC-ColonDB > 0.8266
   - ETIS > 0.7980

2. **Exceed every eligible competing arm on EVERY dataset**
   - For each dataset d: `Dice_ELOC(d) > Dice_competitor(d)` for all competitors

3. **At least one dataset improves by ≥0.010 absolute Dice**
   - `max_d [Dice_ELOC(d) - strongest_baseline(d)] ≥ 0.010`

**Gate logic:**
```
strongest_baseline(d) = max(Dice of all eligible controls on d)
delta(d) = Dice_ELOC(d) - strongest_baseline(d)

PASS requires:
  - Every delta(d) > 0
  - At least one delta(d) >= 0.010
```

**Use unrounded numerical values.** A higher five-set mean is insufficient. No gate relaxation.

## 7. Implementation Status

### 7.1 Completed (Committed)

✓ **Phase 0:** Audit addendum documenting final diagnostics discrepancies  
✓ **Phase 2-3:** D4 transformations and mathematical definitions  
✓ **Phase 4-5:** ELOC MaxUp training implementations (graph-based and recompute)  
✓ **Validation enforcement:** Verified complete in Train_noaug.py

**Files:**
- `lib/d4_transforms.py` - D4 group transformations with verification
- `lib/eloc_maxup.py` - MaxUp training implementations
- `research/reports/AUDIT_ADDENDUM_2026-12-09.md`

### 7.2 Remaining for Execution

**Phase 1:** Historical arm audit
- Verify checkpoint provenance for FLIP1, FLIP3
- Determine which arms have validation-selected checkpoints
- Create reuse eligibility matrix
- Identify which baseline corresponds to reference scores (if any)

**Phase 4-5 (continued):** Per-image loss implementation
- Implement per-image PraNet-V2 supervised loss
- Preserve all original heads (4 foreground + 4 background)
- Preserve structure_loss_fgbg formulation
- Create equivalence tests:
  - Mean of per-image losses == original scalar loss
  - Gradients match within numerical tolerance
  - Handle empty foreground masks
  - Handle saturated logits
  - Verify all heads contribute

**Phase 6:** Configuration files
- Create `config_A3_mean_d4.yaml`
- Create `config_A4_max_flip_only.yaml`
- Create `config_A5_eloc.yaml`
- Match historical settings exactly

**Phase 7:** Pre-training verification
- Create `test_eloc_pretrain.py` covering 16 test cases
- Run all tests (CPU where possible, GPU 0 where needed)
- GPU smoke tests: 2 epochs per arm, verify finite losses/gradients
- Measure peak memory and throughput
- Revise compute estimates

**Phase 8:** Training execution
- Train A5 (ELOC): 30 epochs, GPU 0 → `logs_ELOC_A5_s1.txt`
- Train A4 (Flip MaxUp): 30 epochs, GPU 0 → `logs_ELOC_A4_s1.txt`
- Train A3 (Mean D4): 30 epochs, GPU 0 → `logs_ELOC_A3_s1.txt`
- Monitor progress, log metrics
- **Do not stop early unless implementation failure**

**Phase 9:** Validation and benchmark evaluation
- Evaluate secondary validation metrics (8 orientations)
- Run benchmark evaluation on all arms
- Create `results/validation_metrics_A3_A4_A5.json`
- Create `results/benchmark_results_eloc_screening.json`

**Phase 10:** Acceptance gate verification
- Apply strict gate criteria
- Report: datasets won (X/5), largest improvement, all competitors beaten, reference beaten
- Verdict: PASS or FAIL

**Phase 11:** Screening report and delivery
- Create `research/reports/ELOC_SEED1_SCREENING.md`
- Sections: Technical audit, Method, Historical eligibility, Training results, Benchmark comparison, Acceptance verdict, Reproducibility
- Commit and push all results
- Update research/state.md with factual observations

## 8. Integration with Train_noaug.py

**Required additions:**
1. Add ELOC mode flag: `--eloc {0,1,2}` where 0=off, 1=graph-based, 2=recompute
2. Add mean supervision mode: `--mean_supervision {0,1}`
3. Add candidate sampling: `--n_candidates N`, `--candidate_seed S`
4. Import from lib.eloc_maxup and lib.d4_transforms
5. Training loop modifications:
   - Sample candidates per batch
   - Call appropriate step function (eloc_step_graph_based, eloc_step_recompute, mean_supervision_step)
   - Log orientation selection frequencies

**Minimal integration example:**
```python
if opt.eloc:
    from lib.eloc_maxup import eloc_step_graph_based, eloc_step_recompute
    from lib.d4_transforms import sample_d4_candidates
    
    # Sample candidates for this batch
    candidates = [
        sample_d4_candidates(opt.n_candidates, seed=opt.candidate_seed + i)
        for i in range(batchsize)
    ]
    
    if opt.eloc == 1:
        loss = eloc_step_graph_based(model, images, gts, HOST, candidates, optimizer, scaler)
    else:
        loss = eloc_step_recompute(model, images, gts, HOST, candidates, optimizer, scaler)
```

## 9. Known Limitations and Future Work

**Current scope (single-seed screening):**
- Seed 1 only, no multi-seed statistical inference
- 30 epochs initial screening, not full convergence
- PraNet-V2 only, not Polyp-PVT
- No causal mechanism claims from single-seed results

**Deferred to multi-seed phase (if screening passes):**
- Seeds 2-6 for statistical significance
- Paired t-tests and confidence intervals
- Region-wise MaxUp variants
- SoftMaxUp alternatives
- Alternative candidate counts (5, 7, all 8)
- Full D4 vs subset comparisons
- Longer training (50-100 epochs)

**Not in scope:**
- Test-time augmentation in primary evaluation
- Additional consistency mechanisms
- Feature distillation
- EMA teacher models
- Architecture modifications
- Automatic hyperparameter sweeps

## 10. Next Steps

1. **Immediate:** Complete per-image PraNet-V2 loss implementation with tests
2. **Phase 7:** Pre-training verification and smoke tests
3. **Phase 8:** Execute training (requires ~5 hours GPU time on GPU 0)
4. **Phase 9-10:** Evaluation and gate verification
5. **Phase 11:** Comprehensive screening report

**Stop condition:** After completing Phase 11 and pushing results. Do not launch seeds 2-6 or Polyp-PVT experiments without independent verification of seed-1 results and explicit authorization.

---

**Implementation status:** Core ELOC components complete and committed. Ready for integration, testing, and execution.

**Estimated time to completion:** 8-12 hours (implementation + testing + 5 hours GPU training + evaluation)

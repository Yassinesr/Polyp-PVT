# Experimental Arms A3, A4, A5 Documentation

This document describes the configuration for arms A3, A4, and A5 for PraNet-V2 seed 1.
All arms use the same initialization, dataset split, seed, and training parameters as historical arms.

## Common Settings (All Arms)

| Setting | Value | Source |
|---------|-------|--------|
| Network | PraNet-V2 (Res2Net-50) | Historical arms |
| Seed | 1 | Task requirement |
| Initialization | res2net50_v1b_26w_4s-3cf99910.pth | Historical arms |
| Dataset split | 1288-image (900 Kvasir + 550 ClinicDB) | Historical arms |
| Resolution | 352×352 | Historical arms |
| Batch size | 8 | Historical arms |
| Optimizer | Adam (β=(0.9, 0.999), no weight decay) | Historical arms |
| LR schedule | Constant 0.0001 | Historical arms |
| Epochs | 30 (loop 1-29) | Screening phase |
| Multi-scale | [0.75, 1.0, 1.25] | Historical arms |
| Supervised objective | Structure loss (foreground + background) | Historical arms |
| Checkpoint selection | ValidationDataset | Task requirement |
| AMP | Mixed precision enabled | Historical arms |

---

## Arm A3: Mean D4 Supervision

**Configuration file:** `_shared/configs/config_A3_mean_d4.yaml`

**Objective:** Multi-view mean supervision on D4 orientations
- L_mean = (1/B) × Σᵢ meanₜ e(i,T)

**Candidate orientations (D4):**
| ID | Transform | Description |
|----|-----------|-------------|
| 0 | I | Identity (no transformation) |
| 4 | H | Horizontal flip |
| 7 | HR | Horizontal flip + 90° rotation |

**Aggregation:** Mean (average loss across all candidates per image)

**Compute budget:**
| Metric | Value |
|--------|-------|
| Images sampled per epoch | 1,288 |
| Candidate forward passes per step | 3 |
| Gradient-enabled forward passes per step | 3 (all candidates) |
| Backward passes per step | 3 |
| Optimizer updates per epoch | 4,669 |
| Total image-passes | 112,056 (4,669 × 3 × 8) |
| Estimated GPU hours | ~12 |

**Notes:**
- All candidates compute gradients (graph-based MaxUp variant)
- Higher memory usage than ELOC (all graphs kept alive)
- Matches A5 in candidate sequence for fair comparison

---

## Arm A4: Max Flip-Only

**Configuration file:** `_shared/configs/config_A4_max_flip_only.yaml`

**Objective:** ELOC-style training with flip orientations only
- L_ELOC = (1/B) × Σᵢ maxₜ e(i,T)

**Candidate orientations (D4):**
| ID | Transform | Description |
|----|-----------|-------------|
| 0 | I | Identity |
| 1 | R | 90° counter-clockwise rotation |
| 2 | R² | 180° rotation |

**Aggregation:** Max (maximum loss across candidates per image)

**Compute budget:**
| Metric | Value |
|--------|-------|
| Images sampled per epoch | 1,288 |
| Candidate forward passes per step | 3 |
| Gradient-enabled forward passes per step | 1 (only max candidate) |
| Backward passes per step | 1 |
| Optimizer updates per epoch | 4,669 |
| Total image-passes | 112,056 (scored) |
| Estimated GPU hours | ~8 |

**Notes:**
- ELOC principle: max per-image loss drives gradient
- Candidate scoring without gradients (recompute variant)
- Only worst-performing candidate per image gets gradient
- Lower memory than A3

---

## Arm A5: ELOC

**Configuration file:** `_shared/configs/config_A5_eloc.yaml`

**Objective:** Error-Level Orientation Consistency with D4 transforms
- L_ELOC = (1/B) × Σᵢ maxₜ e(i,T)

**Candidate orientations (D4):**
| ID | Transform | Description |
|----|-----------|-------------|
| 0 | I | Identity (no transformation) |
| 4 | H | Horizontal flip |
| 7 | HR | Horizontal flip + 90° rotation |

**Aggregation:** Max (maximum loss across candidates per image)

**Compute budget:**
| Metric | Value |
|--------|-------|
| Images sampled per epoch | 1,288 |
| Candidate forward passes per step | 3 |
| Gradient-enabled forward passes per step | 1 (only max candidate) |
| Backward passes per step | 1 |
| Optimizer updates per epoch | 4,669 |
| Total image-passes | 112,056 (scored) |
| Estimated GPU hours | ~8 |

**Notes:**
- ELOC principle: max per-image loss drives gradient
- Same candidate sequence as A3 (task requirement)
- Candidate scoring without gradients (recompute variant)
- Only worst-performing candidate per image gets gradient
- Does NOT enforce prediction consistency (no explicit consistency loss)
- Promotes consistently low supervised errors across orientations

---

## A3 vs A5 Comparison

| Aspect | A3 (Mean D4) | A5 (ELOC) |
|--------|--------------|-----------|
| Candidates | [0, 4, 7] | [0, 4, 7] |
| Aggregation | Mean | Max |
| Gradients per step | 3 | 1 |
| Memory | Higher (all graphs) | Lower (recompute) |
| GPU hours | ~12 | ~8 |

**Key distinction:** A3 averages gradients from all candidates; A5 only updates on the worst-performing candidate per image.

---

## ELOC Method Details

The ELOC (Error-Level Orientation Consistency) method implements MaxUp-style training:

1. **Scoring phase (no gradients):** Evaluate all candidate transformations for each image
2. **Selection:** Identify the worst-performing candidate per image (max loss)
3. **Training phase (with gradients):** Only the worst candidate's transformation gets backpropagated

**Per-image loss:** L_i = max{L(i, T₁), L(i, T₂), ..., L(i, Tₙ)}

**Batch loss:** L = (1/B) × Σᵢ L_i

This approach avoids the high memory cost of graph-based MaxUp while still promoting robustness across orientations.

---

*Generated: 2026-12-09*
*Based on historical PraNet-V2 seed-1 arms audit*

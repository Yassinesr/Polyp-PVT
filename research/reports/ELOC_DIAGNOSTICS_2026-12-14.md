---
type: report
status: exploratory
description: Frozen ERF readouts and cross-orientation results for the stage 2 design.
---
# ELOC diagnostic synthesis, 14 December 2026

Prior analysis of final_readonly_audit_20261214_095651.zip and cross_orientation_s1.json. Original outputs are external to Git. These findings were transcribed from the reviewed analysis. No rerun took place.

## Provenance
[Probe](../../probe_cross_orientation.py) at e54191e867c11535da9e6a28508d118cc28dc29c. Frozen ERF base, readouts fit on pixel_fit and region_fit, 129 development images. The owner confirmed the 115 flagged pairs were distinct. Patient independence remains unknown.

- Checkpoint SHA-256: 52809bfa9a0000527ffdd2c21db8d6827b9ffe212a5458bbaf12f5991a878ac8
- Split SHA-256: 7f94dc08a8c28d0086b45880a5c47292c5f01ff02bf6716a7b86ce07dfc1b443

## Earlier evidence
Layer 3 exceeded RFB3 by 6.11 points in shared-FN PCA32 linear AUC. On the same 49 images, overall and distant differences were 10.93 and 11.05 points. Distance alone cannot explain the contrast between populations. Full layer 3 correction precision was 13.36% versus 16.16% for mean-view logits.

The later distribution audit gave A6 a distinct-source mean of +0.821 Dice points and trimmed mean of +0.083. The [original report](MULTIVIEW_FUSION_EXTERNAL_ANALYSIS_2026-12-11.md) gives +0.825. ETIS wins were 53.57% versus the earlier 64.8%. Check raw rows and tie conventions before resolving the discrepancy.

## Cross-orientation results
Each image supplied 8,192 sampled foreground/background pairs with replacement. Mixed and shared losses mean correct encoder ordering in all views followed by incorrect transformed ordering in some or all views respectively. No repeated-upright sign changes occurred.

| PCA32 linear stage | Mixed | Shared | Matched images | Shared minus mixed upright FN rate in pp, image bootstrap 95% interval |
|---|---:|---:|---:|---:|
| 2 | 4.389% | 0.190% | 124 | +7.83 [3.61,11.94] |
| 3 | 3.158% | 0.229% | 60 | −0.84 [−10.23,8.31] |
| 4 | 1.084% | 0.024% | 19 | −0.77 [−7.79,5.26] |

The stage 2 full linear interval crossed zero. Sparse matching, one checkpoint and repeated development use limit interpretation. Pair counts cannot establish unique pixel coverage, causation or a training gain.

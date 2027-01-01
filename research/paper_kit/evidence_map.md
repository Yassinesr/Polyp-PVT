---
type: index
description: "Every number in the paper draft and the record it comes from; and the parts of this repository the paper does not use."
---

# Where every number in the paper comes from

For [main.tex](main.tex) as of 1 Jan 2027. "FCT" is `S3FUP_L80` on Polyp-PVT and `PRANETV2_S3FUP_L320` on PraNet-V2.

| Paper | Record | Rows and outputs |
|---|---|---|
| Table 1; index 8.1-15.6%; training images 2.1-8.5% | [EXP-24](../experiments/EXP-24.md) | `evidence/tables/flip_gap.tsv` |
| Sect. 2, six other orientations 1.17, 1.26, 1.83 times | [EXP-28](../experiments/EXP-28.md) | `evidence/tables/orient_gap.tsv` |
| Sect. 3, preference 3.4 and 3.3 points, reversed 2.3 and 2.0 | [EXP-32](../experiments/EXP-32.md), [EXP-34](../experiments/EXP-34.md) | `evidence/tables/cause.tsv` |
| Sect. 3, 25, 50 and 75% turned | [EXP-36](../experiments/EXP-36.md) | `evidence/tables/mix.tsv` |
| Sect. 3, only the polyp turned: 1.7 and 1.6 | [EXP-33](../experiments/EXP-33.md) | the report, post hoc check |
| Sect. 3, systematic part 4-22%; shifts | [EXP-32](../experiments/EXP-32.md) | the report |
| Sect. 4, training images 6.4 to 1.2% | [EXP-35](../experiments/EXP-35.md) | `flip_gap.tsv`, column `train` |
| Sect. 4, lambda 8; Fig. 3 at 16 and 32 | [EXP-40](../experiments/EXP-40.md) | `evidence/runs/lambda_pvt.txt`, `evidence/tables/lambda_pvt_test_*.tsv` |
| Sect. 4, lambda 32 on 162 validation images | [EXP-37](../experiments/EXP-37.md) | `evidence/tables/ceiling_lambda.txt` |
| Fig. 1 | [figures note](../../evidence/figures/README.md) | `evidence/tables/cause.tsv`, `ceiling.tsv` |
| Fig. 3; Table 2, index; 1.63, 1.54, 1.19; last epoch | [EXP-37](../experiments/EXP-37.md) | `evidence/tables/ceiling.tsv`, `evidence/runs/ceiling_analysis.txt` |
| Flips with rotation: index 6.9, lead 0.68; Dice 86.5 | [EXP-21](../experiments/EXP-21.md) | `evidence/runs/rotation_index.txt`; the report |
| 85% of the images; Table 3, index | [EXP-37](../experiments/EXP-37.md) | computed from `ceiling.tsv` (mean over seeds per image) |
| Table 2 and 3, Dice; 0.50, 0.22, 0.57, 2.17 | [EXP-38](../experiments/EXP-38.md) | `evidence/runs/final_five_*.txt` |
| PolypGen 2.26 (PraNet-V2) | [EXP-38](../experiments/EXP-38.md) | `evidence/runs/final_polypgen_*.txt` |
| PolypGen, same direction at all six hospitals (post hoc) | [EXP-39](../experiments/EXP-39.md) | `evidence/runs/polypgen_robust.txt` |
| PolypGen: index, 1.36, 2.06, 1.82; flips' Dice, -0.10, 0.00; Table 3, last row; 0.59 | [EXP-39](../experiments/EXP-39.md) | `evidence/tables/polypgen_index.tsv`, `evidence/runs/polypgen_flips.txt`, `final_polypgen_*.txt` |
| Last epoch and in-domain pick: 0.98, 1.02, 1.54, 0.61 | [EXP-38](../experiments/EXP-38.md), post hoc notes | `evidence/runs/last_epoch_dice.txt`, `final_indomain_pick.txt` |
| PolypGen 0.62 (Polyp-PVT) | [EXP-27](../experiments/EXP-27.md) | the report |
| Test-time augmentation: -0.04 and 0.05 | [note](../notes/2027-01-01_test_time_augmentation.md) | `evidence/logs/logs_measure_C.txt` |
| Worst-orientation Dice | [EXP-37](../experiments/EXP-37.md), post hoc note | `evidence/runs/worst_view.txt` |
| Bias and instability left | [EXP-38](../experiments/EXP-38.md) | `evidence/runs/final_bias.txt` |
| 40-53% and 13-24% by orientation: both networks, against no flips, seeds 1-3 | [EXP-29](../experiments/EXP-29.md), [EXP-38](../experiments/EXP-38.md) | `orient_gap.tsv`, `orient_gap_fct.tsv`, `orient_gap_final.tsv` |

## Not used by the paper

Kept as records, not deleted. Do not take a number from them for the paper.

- **The earlier FCT** (`S3LMUP`, `PRANETV2_S3LMUP`, `S3SIG`, `S3ERR`, `S3REL*`, `*GATE`) and its sweeps: EXP-01, 04 to 09, 14, 16, 17, 21 to 23. Their comparisons with flips are cited in [CLM-06](../claims/CLM-06.md).
- **Feature origin and gradients:** EXP-10, 11, 13, 20.
- **Shading and light:** EXP-19, and the light arms of EXP-33.
- **ELOC, ERF, binary attention, RFB3, the A6 diagnostics (7-11 Dec):** the reports `ELOC_*`, `ERF_*`, `BINARY_ATTENTION_SCREEN`, `RFB3_*`, `PHASE*`, `FAILURE_MECHANISM_*`, `MULTIVIEW_FUSION_*`, `EXTERNAL_GENERALIZATION_*`, `FINAL_DIAGNOSTIC_SYNTHESIS`.
- **The index as a warning of failed masks:** EXP-30, 31. Cut on 31 Dec by the author; one sentence in the discussion names it as future work.
- **WDNet:** [DEC-28](../decisions/DEC-28.md), stopped after one vanilla run.
- **Rules fixed in advance that were not met** are in the reports and in [CLM-06](../claims/CLM-06.md); the paper should not say that all of them were.

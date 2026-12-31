---
type: claim
id: CLM-01
title: "FCT beats vanilla training"
description: "FCT beats vanilla training - supported on both networks"
status: "supported on both networks"
experiments: [EXP-01, EXP-06, EXP-09, EXP-12, EXP-26, EXP-27, EXP-38]
---

# CLM-01 FCT beats vanilla training

**Status:** supported on both networks

**Evidence (numbers as the reports give them, Dice points):** Polyp-PVT five-set +0.52 pp [+0.15, +0.90], 6/6 (DISSECTION); PolypGen pooled +0.86 pp [+0.37, +1.34] (POLYPGEN). PraNet-V2 five-set +1.68 [+0.69, +2.67], 6/6; PolypGen +2.36 [+1.00, +3.71], 6/6 (PRANETV2_VIEWS, POLYPGEN). Under the in-domain pick, Polyp-PVT's unseen-set gain falls from +0.62 to +0.04; PraNet-V2's holds (INDOMAIN_PICK).

The paper's FCT is now the unweighted one (λ 8, DEC-30): Polyp-PVT five-set +0.57 pp [+0.20, +0.95], 5/6, from ETIS (+1.59 [+0.83, +2.36], 6/6), the other four sets each within noise ([CONSISTENCY_FOLLOWUPS](../reports/CONSISTENCY_FOLLOWUPS_1288.md)); PolypGen +0.62 [+0.20, +1.04], 6/6 ([EXP-27](../experiments/EXP-27.md)). PraNet-V2 five-set +1.96 [+1.24, +2.68], 6/6 ([EXP-26](../experiments/EXP-26.md)); PolypGen +2.50 [+0.52, +4.47], 6/6.

**Experiments:** [EXP-01](../experiments/EXP-01.md), [EXP-06](../experiments/EXP-06.md), [EXP-09](../experiments/EXP-09.md), [EXP-12](../experiments/EXP-12.md), [EXP-26](../experiments/EXP-26.md), [EXP-27](../experiments/EXP-27.md), [EXP-38](../experiments/EXP-38.md)

**Reports (the evidence):** [DISSECTION_1288.md](../../research/reports/DISSECTION_1288.md), [INDOMAIN_PICK_1288.md](../../research/reports/INDOMAIN_PICK_1288.md), [POLYPGEN_1288.md](../../research/reports/POLYPGEN_1288.md), [PRANETV2_VIEWS_1288.md](../../research/reports/PRANETV2_VIEWS_1288.md)

**Update, 31 Dec (the paper's FCT, [FINAL_SCORES_1288](../reports/FINAL_SCORES_1288.md)):** PraNet-V2 at lambda 32: PolypGen +2.26 [+0.86, +3.65], 5/6; five sets +2.17 [+0.90, +3.44], 6/6. Last epoch, five sets: Polyp-PVT +1.02 [+0.35, +1.69], PraNet-V2 +5.96 [+4.09, +7.83], both 6/6. With the epoch picked on Kvasir and ClinicDB, the mean of the three unseen sets: Polyp-PVT +0.61 [-0.14, +1.36], not shown; PraNet-V2 +3.51 [-0.05, +7.07], not shown.

**Safe version (what the paper can say):** FCT improves Dice over training without flips on both networks, on the five test sets (best epoch and last epoch) and on unseen hospitals (PolypGen).

**Discrepancies and caveats:** Discrepancy, not resolved here: POLYPGEN_PER_IMAGE.md gives a different pooled column for PVT_VANILLA and S3LMUP than POLYPGEN_1288.md (e.g. 0.7976 vs 0.8230), probably a different pooling. The tracker uses POLYPGEN_1288.md.

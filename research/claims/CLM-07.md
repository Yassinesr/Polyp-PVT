---
type: claim
id: CLM-07
title: "Plain flips give most of FCT's unseen-hospital gain"
description: "Plain flips give most of FCT's unseen-hospital gain - supported; reported in the paper (DEC-42)"
status: "supported; reported in the paper (DEC-42)"
experiments: [EXP-06, EXP-17, EXP-27, EXP-38, EXP-39]
---

# CLM-07 Plain flips give most of FCT's unseen-hospital gain

**Status:** supported; reported in the paper (DEC-42)

**Evidence (numbers as the reports give them, Dice points):** PolypGen pooled gains over vanilla: plain flips +1.79 of FCT's +2.36 on PraNet-V2 (76%; random flips at FCT compute +2.26, 96%); +0.74 of +0.86 on Polyp-PVT (86%) (FCT_VS_FLIPS_POLYPGEN, POLYPGEN). Ratios computed in research/history/HANDOVER.md section 5.

**Experiments:** [EXP-06](../experiments/EXP-06.md), [EXP-17](../experiments/EXP-17.md), [EXP-27](../experiments/EXP-27.md), [EXP-38](../experiments/EXP-38.md)

**Reports (the evidence):** [FCT_VS_FLIPS_POLYPGEN_1288.md](../../research/reports/FCT_VS_FLIPS_POLYPGEN_1288.md), [POLYPGEN_1288.md](../../research/reports/POLYPGEN_1288.md)

**Update, 31 Dec (the paper's FCT):** pooled Dice on PolypGen: Polyp-PVT plain flips 82.88, FCT 82.76; PraNet-V2 plain flips 77.95, equal-cost flips 78.42, FCT 78.41. Polyp-PVT equal-cost flips 82.86. Level on both networks. What differs there is the orientation index: on Polyp-PVT FCT is 1.36 points [0.75, 1.98] below equal-cost flips ([POLYPGEN_FLIPS_1288](../reports/POLYPGEN_FLIPS_1288.md)).

**Safe version (what the paper can say):** At unseen hospitals, flips and FCT give about the same Dice; on Polyp-PVT FCT's masks are steadier.

**Discrepancies and caveats:** The ratios use the earlier, label-weighted FCT (`S3LMUP`, `PRANETV2_S3LMUP`). The paper's tables use the unweighted FCT at λ 8, whose PolypGen gains over the same vanilla runs are +0.62 (Polyp-PVT) and +2.50 (PraNet-V2) ([POLYPGEN_UNWEIGHTED_1288.md](../reports/POLYPGEN_UNWEIGHTED_1288.md)); against those, plain flips' +0.74 and +1.79 are 119% and 72%. Not resolved.

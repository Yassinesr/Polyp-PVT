---
type: claim
id: CLM-07
title: "Plain flips give most of FCT's unseen-hospital gain"
description: "Plain flips give most of FCT's unseen-hospital gain - computed from report numbers"
status: "computed from report numbers"
experiments: [EXP-06, EXP-17]
---

# CLM-07 Plain flips give most of FCT's unseen-hospital gain

**Status:** computed from report numbers

**Evidence (numbers as the reports give them, Dice points):** PolypGen pooled gains over vanilla: plain flips +1.79 of FCT's +2.36 on PraNet-V2 (76%; random flips at FCT compute +2.26, 96%); +0.74 of +0.86 on Polyp-PVT (86%) (FCT_VS_FLIPS_POLYPGEN, POLYPGEN). Ratios computed in research/history/HANDOVER.md section 5.

**Experiments:** [EXP-06](../experiments/EXP-06.md), [EXP-17](../experiments/EXP-17.md)

**Reports (the evidence):** [FCT_VS_FLIPS_POLYPGEN_1288.md](../../research/reports/FCT_VS_FLIPS_POLYPGEN_1288.md), [POLYPGEN_1288.md](../../research/reports/POLYPGEN_1288.md)

**Safe version (what the paper can say):** Plain flips reproduce 76-86% of FCT's PolypGen gain.

**Discrepancies and caveats:** The ratios use the earlier, label-weighted FCT (`S3LMUP`, `PRANETV2_S3LMUP`). The paper's tables use the unweighted FCT at λ 8, whose PolypGen gains over the same vanilla runs are +0.62 (Polyp-PVT) and +2.50 (PraNet-V2) ([POLYPGEN_UNWEIGHTED_1288.md](../reports/POLYPGEN_UNWEIGHTED_1288.md)); against those, plain flips' +0.74 and +1.79 are 119% and 72%. The paper draft (`research/paper_kit/main.tex`, 27 Dec) gives both gains and no ratio. Not resolved.

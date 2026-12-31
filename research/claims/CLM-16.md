---
type: claim
id: CLM-16
title: "Agreement closes the part of the disagreement that flips leave open"
description: "Agreement closes the part of the disagreement that flips leave open - supported on both networks, but the part differs"
status: "supported on both networks, but the part differs"
experiments: [EXP-35, EXP-38]
---

# CLM-16 Agreement closes the part of the disagreement that flips leave open

**Status:** supported on both networks, but the part differs

**Evidence:** share of vanilla's change left, equal-cost flips against FCT. Polyp-PVT: systematic bias 0.21 and 0.23, instability 0.82 and 0.65. PraNet-V2: bias 0.39 and 0.20, instability 0.68 and 0.68.

**Experiments:** [EXP-35](../experiments/EXP-35.md), [EXP-38](../experiments/EXP-38.md)

**Reports (the evidence):** [FINAL_SCORES_1288.md](../reports/FINAL_SCORES_1288.md), [FLIPS_VS_FCT_BIAS_1288.md](../reports/FLIPS_VS_FCT_BIAS_1288.md)

**Safe version (what the paper can say):** On Polyp-PVT FCT's lead over equal-cost flips lies in the instability; on PraNet-V2 it lies in the systematic bias.

**Discrepancies and caveats:** against plain flips at normal cost, FCT is level on the bias on both networks ([DEC-38](../decisions/DEC-38.md)), so "FCT removes the bias better than flips" is not a general claim. Intervals are over images, not seeds.

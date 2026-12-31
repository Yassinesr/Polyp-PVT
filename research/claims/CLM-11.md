---
type: claim
id: CLM-11
title: "FCT is insensitive to its weights λ and a"
description: "FCT is insensitive to its weights λ and a - supported for Dice with the earlier FCT; does not hold for the orientation index"
status: "supported for Dice with the earlier FCT; does not hold for the orientation index"
experiments: [EXP-04, EXP-05, EXP-37]
---

# CLM-11 FCT is insensitive to its weights λ and a

**Status:** supported for Dice with the earlier FCT; does not hold for the orientation index

**Evidence (numbers as the reports give them, Dice points):** λ from 0.25 to 2: five-set gain over vanilla +0.0040 to +0.0059, no λ differs from 0.5 (LAMBDA_SWEEP). a = 0.5 / 1 / 1.5 / 2: PolypGen pooled +0.0087 / +0.0100 / +0.0081 / +0.0086 (POLYPGEN).

**Experiments:** [EXP-04](../experiments/EXP-04.md), [EXP-05](../experiments/EXP-05.md), [EXP-37](../experiments/EXP-37.md)

**Reports (the evidence):** [LAMBDA_SWEEP_1288.md](../../research/reports/LAMBDA_SWEEP_1288.md), [POLYPGEN_1288.md](../../research/reports/POLYPGEN_1288.md)

**Update, 31 Dec (the paper's FCT):** the index falls as lambda grows (Polyp-PVT 7.6 to 6.3% from 0.5 to 8; PraNet-V2 9.8 to 8.6% from 8 to 32), so lambda matters for what the paper claims ([CEILING_1288](../reports/CEILING_1288.md)).

**Safe version (what the paper can say):** The strength of the consistency sets how far the index falls; it was chosen per network.

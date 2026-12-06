---
type: claim
id: CLM-11
title: "FCT is insensitive to its weights λ and a"
description: "FCT is insensitive to its weights λ and a - supported"
status: "supported"
experiments: [EXP-04, EXP-05]
---

# CLM-11 FCT is insensitive to its weights λ and a

**Status:** supported

**Evidence (numbers as the reports give them, Dice points):** λ from 0.25 to 2: five-set gain over vanilla +0.0040 to +0.0059, no λ differs from 0.5 (LAMBDA_SWEEP). a = 0.5 / 1 / 1.5 / 2: PolypGen pooled +0.0087 / +0.0100 / +0.0081 / +0.0086 (POLYPGEN).

**Experiments:** [EXP-04](../experiments/EXP-04.md), [EXP-05](../experiments/EXP-05.md)

**Reports (the evidence):** [LAMBDA_SWEEP_1288.md](../../research/reports/LAMBDA_SWEEP_1288.md), [POLYPGEN_1288.md](../../research/reports/POLYPGEN_1288.md)

**Safe version (what the paper can say):** FCT needs no tuning of λ or a.

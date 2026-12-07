---
type: claim
id: CLM-02
title: "FCT's gain is not extra training compute"
description: "FCT's gain is not extra training compute - supported"
status: "supported"
experiments: [EXP-02]
---

# CLM-02 FCT's gain is not extra training compute

**Status:** supported

**Evidence (numbers as the reports give them, Dice points):** Vanilla trained 3x as long: -0.0000 [-0.0048, +0.0048]; FCT minus that: +0.0052 [+0.0008, +0.0096], 5/6 (COMPUTE_CONTROL).

**Experiments:** [EXP-02](../experiments/EXP-02.md)

**Reports (the evidence):** [COMPUTE_CONTROL_1288.md](../../research/reports/COMPUTE_CONTROL_1288.md)

**Safe version (what the paper can say):** Training vanilla three times as long does not reproduce FCT's gain on Polyp-PVT.

**Discrepancies and caveats:** The commit message of 759515db7 says +0.0016; its own summary file says -0.0000. The report notes this; the summary file is the evidence.

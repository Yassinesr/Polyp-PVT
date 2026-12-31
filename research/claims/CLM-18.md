---
type: claim
id: CLM-18
title: "The training images set the systematic preference for one orientation"
description: "The training images set the systematic preference for one orientation - supported on both networks (rules fixed before the runs)"
status: "supported on both networks (rules fixed before the runs)"
experiments: [EXP-32, EXP-34, EXP-36]
---

# CLM-18 The training images set the systematic preference for one orientation

**Status:** supported on both networks (rules fixed before the runs)

**Evidence:** preference for upright, Dice points, with 0, 25, 50, 75 and 100% of the training images upside-down: Polyp-PVT +3.4, +0.7, -0.3, -1.7, -2.3; PraNet-V2 +3.3, +0.9, -0.3, -1.4, -2.0. The systematic part is 4-22% of the mask change.

**Experiments:** [EXP-32](../experiments/EXP-32.md), [EXP-34](../experiments/EXP-34.md), [EXP-36](../experiments/EXP-36.md)

**Reports (the evidence):** [BIAS_CAUSE_1288.md](../reports/BIAS_CAUSE_1288.md), [BIAS_PARTS_1288.md](../reports/BIAS_PARTS_1288.md), [DOSE_RESPONSE_1288.md](../reports/DOSE_RESPONSE_1288.md)

**Safe version (what the paper can say):** The preference follows the share of upside-down training images and is gone at 50%.

**Discrepancies and caveats:** a side point of the paper, one paragraph in Section 3. The asymmetry networks start with is a separate matter ([CLM-09](CLM-09.md)). Not every rule of these experiments was met; see their reports.

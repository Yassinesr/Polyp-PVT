---
type: claim
id: CLM-13
title: "No polyp network gives the same mask in every orientation"
description: "No polyp network gives the same mask in every orientation - supported on the six networks probed"
status: "supported on the six networks probed"
experiments: [EXP-24, EXP-28]
---

# CLM-13 No polyp network gives the same mask in every orientation

**Status:** supported on the six networks probed

**Evidence:** orientation index 8.1-15.6% on the five test sets; 11.0-15.6% for the four recipes without flips, 8.1% and 9.1% for the two with flips. On the training images 2.1-8.5%.

**Experiments:** [EXP-24](../experiments/EXP-24.md), [EXP-28](../experiments/EXP-28.md)

**Reports (the evidence):** [ORIENTATION_AUDIT_1288.md](../reports/ORIENTATION_AUDIT_1288.md), [ORIENTATION_D4_1288.md](../reports/ORIENTATION_D4_1288.md)

**Safe version (what the paper can say):** Mirroring an image changes the masks of all six networks by 8.1-15.6% on average.

**Discrepancies and caveats:** descriptive: the networks differ in design as well as in flips. HGM has three seeds. ASGNet's recipe has left-right flips, rotation and crops. The six share three kinds of encoder.

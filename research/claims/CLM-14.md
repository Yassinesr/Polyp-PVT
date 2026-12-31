---
type: claim
id: CLM-14
title: "At equal training cost, flips stop short of FCT's orientation index"
description: "At equal training cost, flips stop short of FCT's orientation index - supported on both networks (rules fixed before the runs)"
status: "supported on both networks (rules fixed before the runs)"
experiments: [EXP-37]
---

# CLM-14 At equal training cost, flips stop short of FCT's orientation index

**Status:** supported on both networks (rules fixed before the runs)

**Evidence:** equal-cost flips minus FCT, index points: Polyp-PVT +1.63 [0.96, 2.30], 6/6; PraNet-V2 (lambda 32) +1.19 [0.39, 2.00], 6/6. Last epoch, Polyp-PVT: +1.63 [0.84, 2.43]. Flips with rotation, same cost, Polyp-PVT: +0.69 [0.07, 1.30].

**Experiments:** [EXP-37](../experiments/EXP-37.md)

**Reports (the evidence):** [CEILING_1288.md](../reports/CEILING_1288.md)

**Safe version (what the paper can say):** At FCT's training cost, flips leave a higher orientation index than FCT on both networks.

**Discrepancies and caveats:** equal cost only; flips trained longer than that were not run. With lambda 8, PraNet-V2's FCT only equals the longer flips. Polyp-PVT's lambda 8 was chosen by Dice on the test sets; [DEC-43](../decisions/DEC-43.md) chooses it again. FCT's loss lowers the index directly.

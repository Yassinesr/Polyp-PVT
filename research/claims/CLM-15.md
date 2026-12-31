---
type: claim
id: CLM-15
title: "Showing the views side by side is not enough; comparing them is what lowers the index"
description: "Showing the views side by side is not enough; comparing them is what lowers the index - supported on both networks"
status: "supported on both networks"
experiments: [EXP-37]
---

# CLM-15 Showing the views side by side is not enough; comparing them is what lowers the index

**Status:** supported on both networks

**Evidence:** three views minus FCT, index points: Polyp-PVT +1.54 [0.79, 2.29]; PraNet-V2 (lambda 32) +1.50 [0.54, 2.47], 5/6. On Polyp-PVT three views (7.8%) are level with flips (8.0%). Index at lambda 0.5, 1, 2, 4, 8: 7.6, 7.4, 6.6, 6.7, 6.3%.

**Experiments:** [EXP-37](../experiments/EXP-37.md)

**Reports (the evidence):** [CEILING_1288.md](../reports/CEILING_1288.md)

**Safe version (what the paper can say):** The three views and FCT see the same images; only the consistency differs, and it accounts for the drop in the index.

**Discrepancies and caveats:** about the index, not Dice: see [CLM-03](CLM-03.md). On PraNet-V2, three views (10.1%) are lower than plain flips at one third of the cost (11.4%).

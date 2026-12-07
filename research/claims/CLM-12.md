---
type: claim
id: CLM-12
title: "The networks use polyp shading as a valid shape cue, not a brightness shortcut"
description: "The networks use polyp shading as a valid shape cue, not a brightness shortcut - supported by a pre-registered probe"
status: "supported by a pre-registered probe"
experiments: [EXP-19]
---

# CLM-12 The networks use polyp shading as a valid shape cue, not a brightness shortcut

**Status:** supported by a pre-registered probe

**Evidence (numbers as the report gives them, Dice points):** exaggerating minus flattening the polyp's brightness bump, bright polyps: +10.60 [+8.79, +12.40] (PraNet-V2), +4.38 [+3.02, +5.73] (Polyp-PVT). A round bright bump at a background site is newly predicted as polyp in 0.2% of images on both networks (the same bump darker: 0.1% and 0.0%). A polyp-shaped bump: 0.7-1.5%. Polyps are brighter than their surround in 92% of training images and 86-97% at every unseen set.

**Experiments:** [EXP-19](../experiments/EXP-19.md)

**Reports (the evidence):** [GATE_A_SHADING_1288.md](../../research/reports/GATE_A_SHADING_1288.md)

**Safe version (what the paper can say):** Removing a polyp's shading costs both networks Dice, but a bright bump without a polyp's shape almost never fools them; the shading acts as a shape cue, and the brightness-polyp link holds at unseen hospitals as in training.

**Discrepancies and caveats:** the analysis that proposed the shortcut (an outside brainstorm, not in the repo) reported dark polyps as over-represented in PolypGen C5 (28%); measured here, C5 polyps are darker than their surround in 6% of images. Definitions differ.

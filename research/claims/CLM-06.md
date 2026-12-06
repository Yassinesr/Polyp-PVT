---
type: claim
id: CLM-06
title: "FCT beats plain flip augmentation"
description: "FCT beats plain flip augmentation - not supported (three pre-registered tests, none met)"
status: "not supported (three pre-registered tests, none met)"
experiments: [EXP-14, EXP-16, EXP-17]
---

# CLM-06 FCT beats plain flip augmentation

**Status:** not supported (three pre-registered tests, none met)

**Evidence (numbers as the reports give them, Dice points):** Polyp-PVT five sets: +0.40 [-0.22, +1.02] (PVT_FLIPS). PolypGen: PraNet-V2 +0.57 [-0.18, +1.32]; Polyp-PVT +0.11 [-0.50, +0.72] (FCT_VS_FLIPS_POLYPGEN). Unplanned, PraNet-V2 at matched compute: -0.03 [-1.04, +0.99] (FLIP_CONTROL).

**Experiments:** [EXP-14](../experiments/EXP-14.md), [EXP-16](../experiments/EXP-16.md), [EXP-17](../experiments/EXP-17.md)

**Reports (the evidence):** [FCT_VS_FLIPS_POLYPGEN_1288.md](../../research/reports/FCT_VS_FLIPS_POLYPGEN_1288.md), [FLIP_CONTROL_1288.md](../../research/reports/FLIP_CONTROL_1288.md), [PVT_FLIPS_1288.md](../../research/reports/PVT_FLIPS_1288.md)

**Safe version (what the paper can say):** No pre-registered test shows FCT beating plain flips. The intervals cap FCT's advantage at about one Dice point, at 3.3-3.6x the training cost.

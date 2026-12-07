---
type: claim
id: CLM-05
title: "Plain flip augmentation helps"
description: "Plain flip augmentation helps - supported on PraNet-V2 and on PolypGen; not shown on Polyp-PVT's five test sets"
status: "supported on PraNet-V2 and on PolypGen; not shown on Polyp-PVT's five test sets"
experiments: [EXP-15, EXP-16, EXP-17]
---

# CLM-05 Plain flip augmentation helps

**Status:** supported on PraNet-V2 and on PolypGen; not shown on Polyp-PVT's five test sets

**Evidence (numbers as the reports give them, Dice points):** PraNet-V2 FLIP1 minus vanilla, last 10: +3.01 [+2.33, +3.69], 6/6, met; picked on Kvasir + ClinicDB: +1.45 [-0.72, +3.62] (ORIENT). Polyp-PVT: +0.03 [-0.64, +0.69] (PVT_FLIPS). PolypGen flips minus vanilla: +1.79 [+0.17, +3.41] (PraNet-V2), +0.74 (Polyp-PVT) (FCT_VS_FLIPS_POLYPGEN).

**Experiments:** [EXP-15](../experiments/EXP-15.md), [EXP-16](../experiments/EXP-16.md), [EXP-17](../experiments/EXP-17.md)

**Reports (the evidence):** [FCT_VS_FLIPS_POLYPGEN_1288.md](../../research/reports/FCT_VS_FLIPS_POLYPGEN_1288.md), [ORIENT_1288.md](../../research/reports/ORIENT_1288.md), [PVT_FLIPS_1288.md](../../research/reports/PVT_FLIPS_1288.md)

**Safe version (what the paper can say):** Plain random flips at no extra cost improve PraNet-V2 and both networks on unseen hospitals; part of PraNet-V2's last-10 gap is vanilla declining late in training.

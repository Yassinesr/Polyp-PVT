---
type: claim
id: CLM-06
title: "FCT beats plain flip augmentation"
description: "FCT beats plain flip augmentation - partly supported: on Polyp-PVT at equal cost, under some epoch rules; not on PraNet-V2 at the best epoch, not on PolypGen"
status: "partly supported: on Polyp-PVT at equal cost, under some epoch rules; not on PraNet-V2 at the best epoch, not on PolypGen"
experiments: [EXP-14, EXP-16, EXP-17, EXP-38]
---

# CLM-06 FCT beats plain flip augmentation

**Status:** partly supported: on Polyp-PVT at equal cost, under some epoch rules; not on PraNet-V2 at the best epoch, not on PolypGen

**Evidence (numbers as the reports give them, Dice points):** Polyp-PVT five sets: +0.40 [-0.22, +1.02] (PVT_FLIPS). PolypGen: PraNet-V2 +0.57 [-0.18, +1.32]; Polyp-PVT +0.11 [-0.50, +0.72] (FCT_VS_FLIPS_POLYPGEN). Unplanned, PraNet-V2 at matched compute: -0.03 [-1.04, +0.99] (FLIP_CONTROL).

**Experiments:** [EXP-14](../experiments/EXP-14.md), [EXP-16](../experiments/EXP-16.md), [EXP-17](../experiments/EXP-17.md), [EXP-38](../experiments/EXP-38.md)

**Reports (the evidence):** [FCT_VS_FLIPS_POLYPGEN_1288.md](../../research/reports/FCT_VS_FLIPS_POLYPGEN_1288.md), [FLIP_CONTROL_1288.md](../../research/reports/FLIP_CONTROL_1288.md), [PVT_FLIPS_1288.md](../../research/reports/PVT_FLIPS_1288.md)

The three tests above used the earlier FCT and plain flips at normal cost.

**Update, 31 Dec (the paper's FCT against flips at equal cost, Dice points; [FINAL_SCORES_1288](../reports/FINAL_SCORES_1288.md)):**

| Five sets, epoch chosen by | Polyp-PVT | PraNet-V2 |
|---|---|---|
| best five-set mean, official evaluator (DEC-41) | +0.50 [+0.02, +0.99], 5/6 | +0.22 [-0.53, +0.97], 5/6 |
| Kvasir and ClinicDB only (rule of 2 Dec) | +1.02 [+0.29, +1.75], 5/6 | +0.89 [-1.73, +3.51], 4/6 |
| last epoch | +0.98 [-0.29, +2.26], 5/6 | +6.08 [+0.69, +11.47], 6/6 |
| mean of the last 10 | +1.16 [+0.01, +2.31], 5/6 | +2.85 [+1.99, +3.70], 6/6 |

On the three unseen sets with the epoch picked on Kvasir and ClinicDB: Polyp-PVT +1.54 [+0.32, +2.77], 5/6; PraNet-V2 +1.39 [-3.19, +5.98]. PolypGen: PraNet-V2 0.00 [-1.01, +1.01]; Polyp-PVT -0.10 [-0.60, +0.40] ([POLYPGEN_FLIPS_1288](../reports/POLYPGEN_FLIPS_1288.md)). PraNet-V2's other trainings decline late, so its last two rows measure stability of training as much as accuracy.

**Safe version (what the paper can say):** On Polyp-PVT, FCT is ahead of equal-cost flips by 0.50 Dice points on the five sets; on PraNet-V2 no gain is shown. The claim that carries the paper is the orientation index ([CLM-14](CLM-14.md)), not Dice.

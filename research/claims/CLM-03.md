---
type: claim
id: CLM-03
title: "The consistency term adds Dice beyond the three views"
description: "The consistency term adds Dice beyond the three views - not supported for upright Dice; supported for the orientation index and, after the fact, for the worst orientation"
status: "not supported for upright Dice; supported for the orientation index and, after the fact, for the worst orientation"
experiments: [EXP-01, EXP-09, EXP-12, EXP-22, EXP-23, EXP-37, EXP-38]
---

# CLM-03 The consistency term adds Dice beyond the three views

**Status:** not supported for upright Dice; supported for the orientation index and, after the fact, for the worst orientation

**Evidence (numbers as the reports give them, Dice points):** Planned test on PraNet-V2, FCT minus views alone: +0.0018 [-0.0032, +0.0067], not met (PRANETV2_VIEWS). Polyp-PVT: +0.0016 [-0.0030, +0.0062], 3/6 (DISSECTION). Unweighted consistency at λ = 2 minus views alone: +0.0014 [-0.0018, +0.0046], 4/6; FCT minus it: +0.0002, FCT ahead on 5/6; adding a pull between the flipped views: -0.0020 against FCT, 2/6 (CONSISTENCY_FOLLOWUPS).

**Experiments:** [EXP-01](../experiments/EXP-01.md), [EXP-09](../experiments/EXP-09.md), [EXP-12](../experiments/EXP-12.md), [EXP-22](../experiments/EXP-22.md), [EXP-23](../experiments/EXP-23.md), [EXP-37](../experiments/EXP-37.md), [EXP-38](../experiments/EXP-38.md)

**Reports (the evidence):** [DISSECTION_1288.md](../../research/reports/DISSECTION_1288.md), [INDOMAIN_PICK_1288.md](../../research/reports/INDOMAIN_PICK_1288.md), [PRANETV2_VIEWS_1288.md](../../research/reports/PRANETV2_VIEWS_1288.md), [CONSISTENCY_FOLLOWUPS_1288.md](../../research/reports/CONSISTENCY_FOLLOWUPS_1288.md)

**Update, 31 Dec (the paper's FCT):** five sets, upright, official evaluator: Polyp-PVT +0.21 [-0.34, +0.76], PraNet-V2 +0.67 [-0.20, +1.54]; not shown on either ([FINAL_SCORES_1288](../reports/FINAL_SCORES_1288.md)). What the consistency does add is agreement ([CLM-15](CLM-15.md)) and Dice in the worst orientation ([CLM-17](CLM-17.md), post hoc). At the last epoch it is ahead of the three views on both networks (+1.15 [+0.20, +2.09] and +6.81 [+4.23, +9.38]), post hoc.

**Safe version (what the paper can say):** No gain in upright Dice over three views without consistency is shown on either network at the best epoch.

**Discrepancies and caveats:** research/history/STORY.md (old framing, "Let the Label Decide") presents the label-directed consistency as the contribution. Its 3-5 Dec banners say which of its claims no longer hold.

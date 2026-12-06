---
type: claim
id: CLM-09
title: "The middle-stage flip asymmetry is inherited from ImageNet"
description: "The middle-stage flip asymmetry is inherited from ImageNet - supported by the pre-set rule"
status: "supported by the pre-set rule"
experiments: [EXP-10, EXP-11]
---

# CLM-09 The middle-stage flip asymmetry is inherited from ImageNet

**Status:** supported by the pre-set rule

**Evidence (numbers as the reports give them, Dice points):** Stage-3 inherited share 71-114%; the feature pull is cancelled on both networks (FEATURE_ORIGIN).

**Experiments:** [EXP-10](../experiments/EXP-10.md), [EXP-11](../experiments/EXP-11.md)

**Reports (the evidence):** [FEATURE_FLIP_GAP_1288.md](../../research/reports/FEATURE_FLIP_GAP_1288.md), [FEATURE_ORIGIN_1288.md](../../research/reports/FEATURE_ORIGIN_1288.md)

**Safe version (what the paper can say):** Most of the backbone's flip asymmetry is already in the ImageNet weights; training with flips does not remove it.

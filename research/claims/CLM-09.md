---
type: claim
id: CLM-09
title: "The networks enter polyp training flip-asymmetric (ImageNet weights on PVT, backbone default on Res2Net)"
description: "The networks enter polyp training flip-asymmetric - supported, narrowed by the 14 Dec controls"
status: "supported; narrowed by the 14 Dec controls"
experiments: [EXP-10, EXP-11, EXP-20]
---

# CLM-09 The networks enter polyp training flip-asymmetric (ImageNet weights on PVT, backbone default on Res2Net)

**Status:** supported; narrowed by the 14 Dec controls

**Evidence (numbers as the reports give them, Dice points):** Stage-3 inherited share 71-114%; the feature pull is cancelled on both networks (FEATURE_ORIGIN). Controls (FEATURE_CONTROLS): random weights are nearly symmetric on PVTv2 (pretraining ratio 23.39 / 21.94) but as asymmetric as ImageNet on Res2Net (0.88 / 1.35, with ImageNet removing more left-right than upside-down asymmetry); vanilla keeps 81-88% (PVT) and 60% / 89% (PraNet-V2, h / v) of the ImageNet excess.

**Experiments:** [EXP-10](../experiments/EXP-10.md), [EXP-11](../experiments/EXP-11.md), [EXP-20](../experiments/EXP-20.md)

**Reports (the evidence):** [FEATURE_FLIP_GAP_1288.md](../../research/reports/FEATURE_FLIP_GAP_1288.md), [FEATURE_ORIGIN_1288.md](../../research/reports/FEATURE_ORIGIN_1288.md), [FEATURE_CONTROLS_1288.md](../../research/reports/FEATURE_CONTROLS_1288.md)

**Safe version (what the paper can say):** The networks enter polyp training orientation-asymmetric: for the transformer the asymmetry comes from ImageNet pretraining; for the CNN it is the backbone's default, with ImageNet training removing part of the left-right but not the upside-down asymmetry. Training without flips does not correct it. Not "the bias comes from ImageNet" for both networks.

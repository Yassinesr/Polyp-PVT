---
type: claim
id: CLM-03
title: "The consistency term adds Dice beyond the three views"
description: "The consistency term adds Dice beyond the three views - not supported"
status: "not supported"
experiments: [EXP-01, EXP-09, EXP-12, EXP-22, EXP-23]
---

# CLM-03 The consistency term adds Dice beyond the three views

**Status:** not supported

**Evidence (numbers as the reports give them, Dice points):** Planned test on PraNet-V2, FCT minus views alone: +0.0018 [-0.0032, +0.0067], not met (PRANETV2_VIEWS). Polyp-PVT: +0.0016 [-0.0030, +0.0062], 3/6 (DISSECTION). Unweighted consistency at λ = 2 minus views alone: +0.0014 [-0.0018, +0.0046], 4/6; FCT minus it: +0.0002, FCT ahead on 5/6; adding a pull between the flipped views: -0.0020 against FCT, 2/6 (CONSISTENCY_FOLLOWUPS).

**Experiments:** [EXP-01](../experiments/EXP-01.md), [EXP-09](../experiments/EXP-09.md), [EXP-12](../experiments/EXP-12.md), [EXP-22](../experiments/EXP-22.md), [EXP-23](../experiments/EXP-23.md)

**Reports (the evidence):** [DISSECTION_1288.md](../../research/reports/DISSECTION_1288.md), [INDOMAIN_PICK_1288.md](../../research/reports/INDOMAIN_PICK_1288.md), [PRANETV2_VIEWS_1288.md](../../research/reports/PRANETV2_VIEWS_1288.md), [CONSISTENCY_FOLLOWUPS_1288.md](../../research/reports/CONSISTENCY_FOLLOWUPS_1288.md)

**Safe version (what the paper can say):** The three supervised views carry most of FCT's gain (about 70% on Polyp-PVT, 90% on PraNet-V2); adding the consistency term shows no measurable Dice gain at six seeds. Weighted or not, consistency lands about +0.14 to +0.16 above the views on the mean; the label-aware weight gets there at λ = 0.5 (flat from 0.25 to 2), unweighted consistency only at λ = 2.

**Discrepancies and caveats:** research/history/STORY.md (old framing, "Let the Label Decide") presents the label-directed consistency as the contribution. Its 3-5 Dec banners say which of its claims no longer hold.

---
type: claim
id: CLM-10
title: "Picking epochs on the test sets inflates Polyp-PVT's unseen-set gains"
description: "Picking epochs on the test sets inflates Polyp-PVT's unseen-set gains - supported for the earlier FCT; weaker for the one in the paper"
status: "supported for the earlier FCT; weaker for the one in the paper"
experiments: [EXP-12, EXP-38]
---

# CLM-10 Picking epochs on the test sets inflates Polyp-PVT's unseen-set gains

**Status:** supported for the earlier FCT; weaker for the one in the paper

**Evidence (numbers as the reports give them, Dice points):** Polyp-PVT FCT unseen-mean gain: +0.62 under the oracle, +0.04 under the in-domain pick (INDOMAIN_PICK).

**Experiments:** [EXP-12](../experiments/EXP-12.md), [EXP-38](../experiments/EXP-38.md)

**Reports (the evidence):** [INDOMAIN_PICK_1288.md](../../research/reports/INDOMAIN_PICK_1288.md)

**Update, 31 Dec (the paper's FCT, [FINAL_SCORES_1288](../reports/FINAL_SCORES_1288.md)):** over vanilla, unseen mean +0.71 [+0.02, +1.39] under the oracle and +0.61 [-0.14, +1.36] under the in-domain pick: the size holds, the interval includes 0. Over equal-cost flips the in-domain pick gives more, +1.54 [+0.32, +2.77], than the oracle, +0.54 [-0.25, +1.32].

**Safe version (what the paper can say):** On Polyp-PVT, gains over vanilla on the single unseen sets should not be claimed from the oracle rule, ETIS aside (+3.79 [+1.69, +5.90] at the last epoch).

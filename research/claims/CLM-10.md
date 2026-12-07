---
type: claim
id: CLM-10
title: "Picking epochs on the test sets inflates Polyp-PVT's unseen-set gains"
description: "Picking epochs on the test sets inflates Polyp-PVT's unseen-set gains - supported"
status: "supported"
experiments: [EXP-12]
---

# CLM-10 Picking epochs on the test sets inflates Polyp-PVT's unseen-set gains

**Status:** supported

**Evidence (numbers as the reports give them, Dice points):** Polyp-PVT FCT unseen-mean gain: +0.62 under the oracle, +0.04 under the in-domain pick (INDOMAIN_PICK).

**Experiments:** [EXP-12](../experiments/EXP-12.md)

**Reports (the evidence):** [INDOMAIN_PICK_1288.md](../../research/reports/INDOMAIN_PICK_1288.md)

**Safe version (what the paper can say):** On Polyp-PVT, gains on ColonDB, CVC-300 and ETIS should not be claimed from the oracle rule.

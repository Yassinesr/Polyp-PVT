---
type: claim
id: CLM-01
title: "FCT beats vanilla training"
description: "FCT beats vanilla training - supported under the oracle rule; partly under the in-domain pick"
status: "supported under the oracle rule; partly under the in-domain pick"
experiments: [EXP-01, EXP-06, EXP-09, EXP-12]
---

# CLM-01 FCT beats vanilla training

**Status:** supported under the oracle rule; partly under the in-domain pick

**Evidence (numbers as the reports give them, Dice points):** Polyp-PVT five-set +0.52 pp [+0.15, +0.90], 6/6 (DISSECTION); PolypGen pooled +0.86 pp [+0.37, +1.34] (POLYPGEN). PraNet-V2 five-set +1.68 [+0.69, +2.67], 6/6; PolypGen +2.36 [+1.00, +3.71], 6/6 (PRANETV2_VIEWS, POLYPGEN). Under the in-domain pick, Polyp-PVT's unseen-set gain falls from +0.62 to +0.04; PraNet-V2's holds (INDOMAIN_PICK).

**Experiments:** [EXP-01](../experiments/EXP-01.md), [EXP-06](../experiments/EXP-06.md), [EXP-09](../experiments/EXP-09.md), [EXP-12](../experiments/EXP-12.md)

**Reports (the evidence):** [DISSECTION_1288.md](../../research/reports/DISSECTION_1288.md), [INDOMAIN_PICK_1288.md](../../research/reports/INDOMAIN_PICK_1288.md), [POLYPGEN_1288.md](../../research/reports/POLYPGEN_1288.md), [PRANETV2_VIEWS_1288.md](../../research/reports/PRANETV2_VIEWS_1288.md)

**Safe version (what the paper can say):** FCT improves Dice over vanilla on both networks, on the five test sets (oracle checkpoint) and on unseen hospitals (PolypGen). On Polyp-PVT the unseen-set gain on the five test sets depends on picking the epoch on those sets.

**Discrepancies and caveats:** Discrepancy, not resolved here: POLYPGEN_PER_IMAGE.md gives a different pooled column for PVT_VANILLA and S3LMUP than POLYPGEN_1288.md (e.g. 0.7976 vs 0.8230), probably a different pooling. The tracker uses POLYPGEN_1288.md.

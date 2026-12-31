---
type: experiment
id: EXP-29
title: "Does FCT fix the orientations it never trains on?"
description: "2026-12-21: \"FCT removes about half of the bias under the two flips it trains on (Polyp-PVT -45% and -53%, PraNet-V2 -33% and -37%) and under their composition, the ..."
date: 2026-12-21
status: "complete"
hypothesis: "Flip-consistency training also lowers the bias under quarter turns and transposes, which it never sees."
preregistered: "no (descriptive, DEC-31 probe extended to FCT)"
host: "Polyp-PVT (PVT-v2-b2), AdamW 1e-4, batch 16, 99 epochs; PraNet-V2 (Res2Net-50), Adam 1e-4, batch 8, 29 epochs (inference only)"
training_split: "1,288 of the 1,450 images of the usual training split"
experiment_arms: [S3FUP_L80, PRANETV2_S3FUP_L80, PVT_VANILLA, PRANETV2_VANILLA]
seeds: "1-3"
primary_metric: "mask change under each of the 7 non-trivial D4 transforms (orient_gap.py), test mean"
checkpoint_selection: "oracle: best five-set epoch (supervisor rule, D15)"
compute_matching: "n/a (inference)"
implementation_commit: "4e15ca92d"
result_commit: "this commit"
launcher: "orient_gap.py"
result_report: research/reports/ORIENTATION_D4_1288.md
report_sha: 8b02bb5345078d1b6ef30ff7563b8dd5be280531
raw_evidence: [evidence/tables/orient_gap_fct.tsv, evidence/tables/orient_gap.tsv]
verdict: "\"FCT removes about half of the bias under the two flips it trains on (Polyp-PVT -45% and -53%, PraNet-V2 -33% and -37%) and under their composition, the half turn (-40%, -36%), which it never sees directly. Under the quarter turns and transposes it removes only 13-24%, leaving them the largest remaining bias (10.6% and 15.9%). Flip training transfers only partly to orientations outside the flip group.\""
supersedes: "none"
related_experiments: [EXP-28, EXP-26]
---

# EXP-29 Does FCT fix the orientations it never trains on?

**Verdict (quoted from the report):** "FCT removes about half of the bias under the two flips it trains on (Polyp-PVT -45% and -53%, PraNet-V2 -33% and -37%) and under their composition, the half turn (-40%, -36%), which it never sees directly. Under the quarter turns and transposes it removes only 13-24%, leaving them the largest remaining bias (10.6% and 15.9%). Flip training transfers only partly to orientations outside the flip group."

- **Hypothesis:** Flip-consistency training also lowers the bias under quarter turns and transposes, which it never sees.
- **Pre-registered:** no (descriptive, DEC-31 probe extended to FCT)
- **Network and recipe:** Polyp-PVT (PVT-v2-b2), AdamW 1e-4, batch 16, 99 epochs; PraNet-V2 (Res2Net-50), Adam 1e-4, batch 8, 29 epochs (inference only)
- **Arms:** `S3FUP_L80`, `PRANETV2_S3FUP_L80`, `PVT_VANILLA`, `PRANETV2_VANILLA`; seeds 1-3
- **Primary metric:** mask change under each of the 7 non-trivial D4 transforms (orient_gap.py), test mean. **Checkpoint:** oracle: best five-set epoch (supervisor rule, D15)
- **Compute:** n/a (inference)
- **Report:** [ORIENTATION_D4_1288.md](../../research/reports/ORIENTATION_D4_1288.md)
- **Launcher:** orient_gap.py
- **Raw evidence:** `evidence/tables/orient_gap_fct.tsv`, `evidence/tables/orient_gap.tsv` (per-run rows: [runs.tsv](../artifacts/runs.tsv))
- **Commits:** implementation 4e15ca92d; results this commit
- **Related:** [EXP-28](EXP-28.md), [EXP-26](EXP-26.md)

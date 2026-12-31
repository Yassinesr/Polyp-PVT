---
type: experiment
id: EXP-28
title: "Orientation bias across the eight orientations of the square"
description: "2026-12-21: \"Orientation bias is not about flips: every network is most stable under the left-right flip it saw in pretraining or training, and about equally unstable ..."
date: 2026-12-21
status: "complete"
hypothesis: "Networks are biased under orientations other than the two flips, most under those pretraining never shows."
preregistered: "yes, 20 Dec (DEC-31, descriptive)"
host: "Polyp-PVT, PraNet-V2, ASGNet, vanilla checkpoints (inference only)"
training_split: "1,288 of the 1,450 images of the usual training split"
experiment_arms: [PVT_VANILLA, PRANETV2_VANILLA, ASGNET_VANILLA]
seeds: "1-3"
primary_metric: "mask change under each of the 7 non-trivial D4 transforms (orient_gap.py), test mean"
checkpoint_selection: "oracle: best five-set epoch (supervisor rule, D15)"
compute_matching: "n/a (inference)"
implementation_commit: "4e15ca92d"
result_commit: "this commit"
launcher: "orient_gap.py"
result_report: research/reports/ORIENTATION_D4_1288.md
report_sha: 8b02bb5345078d1b6ef30ff7563b8dd5be280531
raw_evidence: [evidence/tables/orient_gap.tsv]
verdict: "\"Orientation bias is not about flips: every network is most stable under the left-right flip it saw in pretraining or training, and about equally unstable under the six other orientations of the square, quarter turns included (Polyp-PVT 13.0-13.8%, PraNet-V2 17.1-20.0%, ASGNet 11.6-11.9%, against 11.6%, 14.9% and 6.4% for the left-right flip). Training on left-right flips (ASGNet) removes that one only.\""
supersedes: "none"
related_experiments: [EXP-24, EXP-20]
---

# EXP-28 Orientation bias across the eight orientations of the square

**Verdict (quoted from the report):** "Orientation bias is not about flips: every network is most stable under the left-right flip it saw in pretraining or training, and about equally unstable under the six other orientations of the square, quarter turns included (Polyp-PVT 13.0-13.8%, PraNet-V2 17.1-20.0%, ASGNet 11.6-11.9%, against 11.6%, 14.9% and 6.4% for the left-right flip). Training on left-right flips (ASGNet) removes that one only."

- **Hypothesis:** Networks are biased under orientations other than the two flips, most under those pretraining never shows.
- **Pre-registered:** yes, 20 Dec (DEC-31, descriptive)
- **Network and recipe:** Polyp-PVT, PraNet-V2, ASGNet, vanilla checkpoints (inference only)
- **Arms:** `PVT_VANILLA`, `PRANETV2_VANILLA`, `ASGNET_VANILLA`; seeds 1-3
- **Primary metric:** mask change under each of the 7 non-trivial D4 transforms (orient_gap.py), test mean. **Checkpoint:** oracle: best five-set epoch (supervisor rule, D15)
- **Compute:** n/a (inference)
- **Report:** [ORIENTATION_D4_1288.md](../../research/reports/ORIENTATION_D4_1288.md)
- **Launcher:** orient_gap.py
- **Raw evidence:** `evidence/tables/orient_gap.tsv` (per-run rows: [runs.tsv](../artifacts/runs.tsv))
- **Commits:** implementation 4e15ca92d; results this commit
- **Related:** [EXP-24](EXP-24.md), [EXP-20](EXP-20.md)

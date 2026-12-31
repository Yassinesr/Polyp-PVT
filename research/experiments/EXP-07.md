---
type: experiment
id: EXP-07
title: "PolypGen per image, FCT vs vanilla (C2 analysis)"
description: "2026-11-10: Analysis, no pass/fail rule; see the report."
date: 2026-11-10
status: "complete"
hypothesis: "Explain FCT's one losing centre (C2) image by image."
preregistered: "no (analysis)"
host: "Polyp-PVT (PVT-v2-b2), AdamW 1e-4, batch 16, 99 epochs"
training_split: "1,288 of the 1,450 images of the usual training split"
experiment_arms: [PVT_VANILLA, S3LMUP]
seeds: "1-6"
primary_metric: "per-image Dice, exact permutation over 924 splits"
checkpoint_selection: "oracle: best five-set epoch (supervisor rule, D15)"
compute_matching: "n/a (inference)"
implementation_commit: "not recorded"
result_commit: "76a5357cc"
launcher: "per_image_compare.py"
result_report: research/reports/POLYPGEN_PER_IMAGE.md
report_sha: 2dd0db1937467c36604dd01bbcd1421728a70d01
raw_evidence: [evidence/tables/POLYPGEN_PER_IMAGE.csv, evidence/measurements/per_image_dice.csv]
verdict: "Analysis, no pass/fail rule; see the report."
supersedes: "none"
related_experiments: [EXP-06]
---

# EXP-07 PolypGen per image, FCT vs vanilla (C2 analysis)

**Verdict (quoted from the report):** Analysis, no pass/fail rule; see the report.

- **Hypothesis:** Explain FCT's one losing centre (C2) image by image.
- **Pre-registered:** no (analysis)
- **Network and recipe:** Polyp-PVT (PVT-v2-b2), AdamW 1e-4, batch 16, 99 epochs
- **Arms:** `PVT_VANILLA`, `S3LMUP`; seeds 1-6
- **Primary metric:** per-image Dice, exact permutation over 924 splits. **Checkpoint:** oracle: best five-set epoch (supervisor rule, D15)
- **Compute:** n/a (inference)
- **Report:** [POLYPGEN_PER_IMAGE.md](../../research/reports/POLYPGEN_PER_IMAGE.md)
- **Launcher:** per_image_compare.py
- **Raw evidence:** `evidence/tables/POLYPGEN_PER_IMAGE.csv`, `evidence/measurements/per_image_dice.csv` (per-run rows: [runs.tsv](../artifacts/runs.tsv))
- **Commits:** implementation not recorded; results 76a5357cc
- **Related:** [EXP-06](EXP-06.md)

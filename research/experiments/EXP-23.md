---
type: experiment
id: EXP-23
title: "Pull between the flipped views"
description: "2026-12-18: \"The pull between flipped views does not join FCT: its six-seed five-set mean is below FCT's (-0.0020 [-0.0045, +0.0006], 2/6), and it loses ColonDB on ..."
date: 2026-12-18
status: "complete"
hypothesis: "Pulling each flipped view toward the other, with the label-aware weight, adds Dice on top of FCT."
preregistered: "yes, 15 Dec (DEC-29, before any run)"
host: "Polyp-PVT (PVT-v2-b2), AdamW 1e-4, batch 16, 99 epochs"
training_split: "1,288 of the 1,450 images of the usual training split"
experiment_arms: [S3LMUP_PAIR, S3LMUP, S3, S3FUP]
seeds: "1-6"
primary_metric: "five-set mean Dice, paired"
checkpoint_selection: "oracle: best five-set epoch (supervisor rule, D15)"
compute_matching: "same as FCT (no extra forward pass)"
implementation_commit: "709740a6f"
result_commit: "c6356bb66"
launcher: "run_consistency.sh pair"
result_report: research/reports/CONSISTENCY_FOLLOWUPS_1288.md
report_sha: bad2aa46575817f029fc7940370a5cdd78c4aab5
raw_evidence: [evidence/logs/logs_S3LMUP_PAIR_s*.txt]
verdict: "\"The pull between flipped views does not join FCT: its six-seed five-set mean is below FCT's (-0.0020 [-0.0045, +0.0006], 2/6), and it loses ColonDB on every seed.\""
supersedes: "none"
related_experiments: [EXP-01, EXP-22]
---

# EXP-23 Pull between the flipped views

**Verdict (quoted from the report):** "The pull between flipped views does not join FCT: its six-seed five-set mean is below FCT's (-0.0020 [-0.0045, +0.0006], 2/6), and it loses ColonDB on every seed."

- **Hypothesis:** Pulling each flipped view toward the other, with the label-aware weight, adds Dice on top of FCT.
- **Pre-registered:** yes, 15 Dec (DEC-29, before any run)
- **Network and recipe:** Polyp-PVT (PVT-v2-b2), AdamW 1e-4, batch 16, 99 epochs
- **Arms:** `S3LMUP_PAIR`, `S3LMUP`, `S3`, `S3FUP`; seeds 1-6
- **Primary metric:** five-set mean Dice, paired. **Checkpoint:** oracle: best five-set epoch (supervisor rule, D15)
- **Compute:** same as FCT (no extra forward pass)
- **Report:** [CONSISTENCY_FOLLOWUPS_1288.md](../../research/reports/CONSISTENCY_FOLLOWUPS_1288.md)
- **Launcher:** run_consistency.sh pair
- **Raw evidence:** `evidence/logs/logs_S3LMUP_PAIR_s*.txt` (per-run rows: [runs.tsv](../artifacts/runs.tsv))
- **Commits:** implementation 709740a6f; results c6356bb66
- **Related:** [EXP-01](EXP-01.md), [EXP-22](EXP-22.md)

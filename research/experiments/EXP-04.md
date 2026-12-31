---
type: experiment
id: EXP-04
title: "Sweep of the consistency weight λ"
description: "2026-11-27: \"FCT is not sensitive to λ over an eightfold range. From λ = 0.25 to λ = 2, the five-set gain over vanilla stays between +0.0040 and +0.0059.\""
date: 2026-11-27
status: "complete"
hypothesis: "FCT is not sensitive to λ."
preregistered: "no"
host: "Polyp-PVT (PVT-v2-b2), AdamW 1e-4, batch 16, 99 epochs"
training_split: "1,288 of the 1,450 images of the usual training split"
experiment_arms: [S3LMUP_L025, S3LMUP_L10, S3LMUP_L20, S3LMUP, PVT_VANILLA]
seeds: "1-6"
primary_metric: "five-set mean Dice, paired"
checkpoint_selection: "oracle: best five-set epoch (supervisor rule, D15)"
compute_matching: "same as FCT"
implementation_commit: "not recorded"
result_commit: "92a99ba86, 648a0a32f"
launcher: "run_lambda.sh"
result_report: research/reports/LAMBDA_SWEEP_1288.md
report_sha: 82b9a08b83f1961a5f742bd78316b479f1594ab8
raw_evidence: [evidence/logs/logs_S3LMUP_L*_s*.txt, evidence/runs/lambda_summary.txt]
verdict: "\"FCT is not sensitive to λ over an eightfold range. From λ = 0.25 to λ = 2, the five-set gain over vanilla stays between +0.0040 and +0.0059.\""
supersedes: "none"
related_experiments: [EXP-05]
---

# EXP-04 Sweep of the consistency weight λ

**Verdict (quoted from the report):** "FCT is not sensitive to λ over an eightfold range. From λ = 0.25 to λ = 2, the five-set gain over vanilla stays between +0.0040 and +0.0059."

- **Hypothesis:** FCT is not sensitive to λ.
- **Pre-registered:** no
- **Network and recipe:** Polyp-PVT (PVT-v2-b2), AdamW 1e-4, batch 16, 99 epochs
- **Arms:** `S3LMUP_L025`, `S3LMUP_L10`, `S3LMUP_L20`, `S3LMUP`, `PVT_VANILLA`; seeds 1-6
- **Primary metric:** five-set mean Dice, paired. **Checkpoint:** oracle: best five-set epoch (supervisor rule, D15)
- **Compute:** same as FCT
- **Report:** [LAMBDA_SWEEP_1288.md](../../research/reports/LAMBDA_SWEEP_1288.md)
- **Launcher:** run_lambda.sh
- **Raw evidence:** `evidence/logs/logs_S3LMUP_L*_s*.txt`, `evidence/runs/lambda_summary.txt` (per-run rows: [runs.tsv](../artifacts/runs.tsv))
- **Commits:** implementation not recorded; results 92a99ba86, 648a0a32f
- **Related:** [EXP-05](EXP-05.md)

---
type: experiment
id: EXP-14
title: "Flips-only control at FCT compute (PraNet-V2)"
description: "2026-12-03: \"Primary: views alone − control, five-set mean, mean of the last 10 evaluations: −1.08 [−2.32, +0.16], p 0.076, views ahead in 1 of 6 seeds.\" \"Under the ..."
date: 2026-12-03
status: "complete"
hypothesis: "The three views beat random flips given the same compute."
preregistered: "yes, 2 Dec (header of run_pranetv2_flipcontrol.sh)"
host: "PraNet-V2 (Res2Net-50), Adam 1e-4, batch 8, 29 epochs (control: 87 epochs, 3 passes)"
training_split: "1,288 of the 1,450 images of the usual training split"
experiment_arms: [PRANETV2_FLIP3, PRANETV2_S3E, PRANETV2_S3, PRANETV2_S3LMUP, PRANETV2_VANILLA]
seeds: "1-6"
primary_metric: "five-set mean over the last 10 evaluations, no epoch picked"
checkpoint_selection: "last 10 (primary); in-domain, last, oracle secondary"
compute_matching: "matched: 14,094 vs 14,007 optimizer steps"
implementation_commit: "not recorded"
result_commit: "6c3a51665"
launcher: "run_pranetv2_flipcontrol.sh"
result_report: research/reports/FLIP_CONTROL_1288.md
report_sha: 6063ee70cde66c1827d57f0cd7e95202a0a4f9bd
raw_evidence: [evidence/logs/logs_PRANETV2_FLIP3_s*.txt, evidence/logs/logs_PRANETV2_S3E_s*.txt, evidence/runs/pranetv2_flipcontrol_summary.txt, evidence/runs/fc_gpu0.out, evidence/runs/fc_gpu1.out]
verdict: "\"Primary: views alone − control, five-set mean, mean of the last 10 evaluations: −1.08 [−2.32, +0.16], p 0.076, views ahead in 1 of 6 seeds.\" \"Under the rule, this means no difference is shown at six seeds.\""
supersedes: "none"
related_experiments: [EXP-09, EXP-15]
---

# EXP-14 Flips-only control at FCT compute (PraNet-V2)

**Verdict (quoted from the report):** "Primary: views alone − control, five-set mean, mean of the last 10 evaluations: −1.08 [−2.32, +0.16], p 0.076, views ahead in 1 of 6 seeds." "Under the rule, this means no difference is shown at six seeds."

- **Hypothesis:** The three views beat random flips given the same compute.
- **Pre-registered:** yes, 2 Dec (header of run_pranetv2_flipcontrol.sh)
- **Network and recipe:** PraNet-V2 (Res2Net-50), Adam 1e-4, batch 8, 29 epochs (control: 87 epochs, 3 passes)
- **Arms:** `PRANETV2_FLIP3`, `PRANETV2_S3E`, `PRANETV2_S3`, `PRANETV2_S3LMUP`, `PRANETV2_VANILLA`; seeds 1-6
- **Primary metric:** five-set mean over the last 10 evaluations, no epoch picked. **Checkpoint:** last 10 (primary); in-domain, last, oracle secondary
- **Compute:** matched: 14,094 vs 14,007 optimizer steps
- **Report:** [FLIP_CONTROL_1288.md](../../research/reports/FLIP_CONTROL_1288.md)
- **Launcher:** run_pranetv2_flipcontrol.sh
- **Raw evidence:** `evidence/logs/logs_PRANETV2_FLIP3_s*.txt`, `evidence/logs/logs_PRANETV2_S3E_s*.txt`, `evidence/runs/pranetv2_flipcontrol_summary.txt`, `evidence/runs/fc_gpu0.out`, `evidence/runs/fc_gpu1.out` (per-run rows: [runs.tsv](../artifacts/runs.tsv))
- **Commits:** implementation not recorded; results 6c3a51665
- **Related:** [EXP-09](EXP-09.md), [EXP-15](EXP-15.md)

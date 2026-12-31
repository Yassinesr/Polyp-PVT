---
type: experiment
id: EXP-01
title: "FCT dissection ladder on Polyp-PVT"
description: "2026-11-09: PVT_VANILLA -> S3LMUP, five-set mean: \"+0.0052 [ +0.0015, +0.0090] 0.016 0.011 6/6 yes\"; ETIS \"+0.0165 [ +0.0088, +0.0242]\". S3 -> S3LMUP: \"+0.0016 [ ..."
date: 2026-11-09
status: "complete; S3UP logs not in the repo (its scores are in the report)"
hypothesis: "FCT (three views + label-directed consistency + lag-or-margin) beats vanilla; the ladder shows which part carries the gain."
preregistered: "no (the ladder was planned; FCT vs vanilla was the first test)"
host: "Polyp-PVT (PVT-v2-b2), AdamW 1e-4, batch 16, 99 epochs"
training_split: "1,288 of the 1,450 images of the usual training split"
experiment_arms: [PVT_VANILLA, S3, S3UP, S3LM, S3LMUP, S3FUP, S3RELUP]
seeds: "1-6"
primary_metric: "five-set mean Dice (eval_dice.py), paired by seed"
checkpoint_selection: "oracle: best five-set epoch (supervisor rule, D15)"
compute_matching: "views arms see each image three times per step; see EXP-02"
implementation_commit: "not recorded"
result_commit: "not recorded"
launcher: "run_dissection.sh"
result_report: research/reports/DISSECTION_1288.md
report_sha: fed923f80c68d4965cee8c9187b00cfc58d735c0
raw_evidence: [evidence/logs/logs_PVT_VANILLA_s*.txt, evidence/logs/logs_S3_s*.txt, evidence/logs/logs_S3LMUP_s*.txt, evidence/logs/logs_S3LM_s*.txt, evidence/logs/logs_S3FUP_s*.txt, evidence/logs/logs_S3RELUP_s*.txt, evidence/runs/seeds_s3lmup.out, evidence/runs/seeds_s3lm.out]
verdict: "PVT_VANILLA -> S3LMUP, five-set mean: \"+0.0052 [ +0.0015, +0.0090] 0.016 0.011 6/6 yes\"; ETIS \"+0.0165 [ +0.0088, +0.0242]\". S3 -> S3LMUP: \"+0.0016 [ -0.0030, +0.0062] ... 3/6 no\"."
supersedes: "none"
related_experiments: [EXP-02, EXP-05, EXP-17]
---

# EXP-01 FCT dissection ladder on Polyp-PVT

**Verdict (quoted from the report):** PVT_VANILLA -> S3LMUP, five-set mean: "+0.0052 [ +0.0015, +0.0090] 0.016 0.011 6/6 yes"; ETIS "+0.0165 [ +0.0088, +0.0242]". S3 -> S3LMUP: "+0.0016 [ -0.0030, +0.0062] ... 3/6 no".

- **Hypothesis:** FCT (three views + label-directed consistency + lag-or-margin) beats vanilla; the ladder shows which part carries the gain.
- **Pre-registered:** no (the ladder was planned; FCT vs vanilla was the first test)
- **Network and recipe:** Polyp-PVT (PVT-v2-b2), AdamW 1e-4, batch 16, 99 epochs
- **Arms:** `PVT_VANILLA`, `S3`, `S3UP`, `S3LM`, `S3LMUP`, `S3FUP`, `S3RELUP`; seeds 1-6
- **Primary metric:** five-set mean Dice (eval_dice.py), paired by seed. **Checkpoint:** oracle: best five-set epoch (supervisor rule, D15)
- **Compute:** views arms see each image three times per step; see EXP-02
- **Report:** [DISSECTION_1288.md](../../research/reports/DISSECTION_1288.md)
- **Launcher:** run_dissection.sh
- **Raw evidence:** `evidence/logs/logs_PVT_VANILLA_s*.txt`, `evidence/logs/logs_S3_s*.txt`, `evidence/logs/logs_S3LMUP_s*.txt`, `evidence/logs/logs_S3LM_s*.txt`, `evidence/logs/logs_S3FUP_s*.txt`, `evidence/logs/logs_S3RELUP_s*.txt`, `evidence/runs/seeds_s3lmup.out`, `evidence/runs/seeds_s3lm.out` (per-run rows: [runs.tsv](../artifacts/runs.tsv))
- **Commits:** implementation not recorded; results not recorded
- **Related:** [EXP-02](EXP-02.md), [EXP-05](EXP-05.md), [EXP-17](EXP-17.md)

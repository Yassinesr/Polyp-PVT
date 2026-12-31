---
type: experiment
id: EXP-02
title: "Compute control: vanilla trained three times as long"
description: "2026-11-17: \"Training three times as long gives vanilla nothing: the five-set mean is -0.0000 [-0.0048, +0.0048]\"; \"FCT beats the compute-matched vanilla by +0.0052 ..."
date: 2026-11-17
status: "complete"
hypothesis: "FCT's gain is not the extra supervised passes its three views give."
preregistered: "no"
host: "Polyp-PVT (PVT-v2-b2), AdamW 1e-4, batch 16, 99 epochs (297 epochs here)"
training_split: "1,288 of the 1,450 images of the usual training split"
experiment_arms: [PVT_VANILLA_3X, PVT_VANILLA, S3LMUP]
seeds: "1-6"
primary_metric: "five-set mean Dice, paired"
checkpoint_selection: "oracle: best five-set epoch (supervisor rule, D15), scored every 3rd epoch"
compute_matching: "matched to FCT in supervised passes"
implementation_commit: "not recorded"
result_commit: "759515db7"
launcher: "run_1288.sh (stage vanilla_3x)"
result_report: research/reports/COMPUTE_CONTROL_1288.md
report_sha: 52f1ad87d47734a02b269633776031e6079de408
raw_evidence: [evidence/logs/logs_PVT_VANILLA_3X_s*.txt, evidence/runs/vanilla3x_summary.txt]
verdict: "\"Training three times as long gives vanilla nothing: the five-set mean is -0.0000 [-0.0048, +0.0048]\"; \"FCT beats the compute-matched vanilla by +0.0052 [+0.0008, +0.0096] on the five-set mean (p 0.028, 5/6 seeds)\"."
supersedes: "none"
related_experiments: [EXP-01]
---

# EXP-02 Compute control: vanilla trained three times as long

**Verdict (quoted from the report):** "Training three times as long gives vanilla nothing: the five-set mean is -0.0000 [-0.0048, +0.0048]"; "FCT beats the compute-matched vanilla by +0.0052 [+0.0008, +0.0096] on the five-set mean (p 0.028, 5/6 seeds)".

- **Hypothesis:** FCT's gain is not the extra supervised passes its three views give.
- **Pre-registered:** no
- **Network and recipe:** Polyp-PVT (PVT-v2-b2), AdamW 1e-4, batch 16, 99 epochs (297 epochs here)
- **Arms:** `PVT_VANILLA_3X`, `PVT_VANILLA`, `S3LMUP`; seeds 1-6
- **Primary metric:** five-set mean Dice, paired. **Checkpoint:** oracle: best five-set epoch (supervisor rule, D15), scored every 3rd epoch
- **Compute:** matched to FCT in supervised passes
- **Report:** [COMPUTE_CONTROL_1288.md](../../research/reports/COMPUTE_CONTROL_1288.md)
- **Launcher:** run_1288.sh (stage vanilla_3x)
- **Raw evidence:** `evidence/logs/logs_PVT_VANILLA_3X_s*.txt`, `evidence/runs/vanilla3x_summary.txt` (per-run rows: [runs.tsv](../artifacts/runs.tsv))
- **Commits:** implementation not recorded; results 759515db7
- **Related:** [EXP-01](EXP-01.md)

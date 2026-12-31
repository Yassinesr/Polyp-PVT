---
type: experiment
id: EXP-03
title: "Rotation-and-flip augmentation baseline"
description: "2026-11-27: \"Against vanilla, the augmentation does not raise the five-set mean: -0.0011 [-0.0039, +0.0017], 2/6 seeds\"; \"FCT, trained 99 epochs, beats this baseline on ..."
date: 2026-11-27
status: "complete"
hypothesis: "Stock orientation augmentation (rotation within ±90° plus flips) is the fair augmentation baseline for FCT."
preregistered: "no"
host: "Polyp-PVT (PVT-v2-b2), AdamW 1e-4 constant, batch 8, AMP off, 300 epochs (299 run), with RandomRotation + flips (from the logs)"
training_split: "1,288 of the 1,450 images of the usual training split"
experiment_arms: [PVT_VANILLA_3X_FLIP, PVT_VANILLA, S3LMUP, S3]
seeds: "1-6"
primary_metric: "five-set mean Dice, paired"
checkpoint_selection: "oracle: best five-set epoch (supervisor rule, D15), scored every epoch (299 evaluations)"
compute_matching: "three times the epochs of vanilla, at batch 8"
implementation_commit: "not recorded"
result_commit: "f906a2f5e (logs added 2026-12-10)"
launcher: "not recorded (no run_1288.sh stage; each log carries its recipe)"
result_report: research/reports/FLIP_BASELINE_1288.md
report_sha: b3ccd74899dbf517aa6d85db2cf227244cadb057
raw_evidence: [evidence/logs/logs_PVT_VANILLA_3X_FLIP_s*.txt, evidence/runs/s3_vs_flip3x_summary.txt]
verdict: "\"Against vanilla, the augmentation does not raise the five-set mean: -0.0011 [-0.0039, +0.0017], 2/6 seeds\"; \"FCT, trained 99 epochs, beats this baseline on the five-set mean: +0.0063 [+0.0011, +0.0115]\". Confounded by rotations; superseded as a flip baseline by EXP-15 to EXP-17."
supersedes: "none"
related_experiments: [EXP-15, EXP-16, EXP-17]
---

# EXP-03 Rotation-and-flip augmentation baseline

**Verdict (quoted from the report):** "Against vanilla, the augmentation does not raise the five-set mean: -0.0011 [-0.0039, +0.0017], 2/6 seeds"; "FCT, trained 99 epochs, beats this baseline on the five-set mean: +0.0063 [+0.0011, +0.0115]". Confounded by rotations; superseded as a flip baseline by EXP-15 to EXP-17.

- **Hypothesis:** Stock orientation augmentation (rotation within ±90° plus flips) is the fair augmentation baseline for FCT.
- **Pre-registered:** no
- **Network and recipe:** Polyp-PVT (PVT-v2-b2), AdamW 1e-4 constant, batch 8, AMP off, 300 epochs (299 run), with RandomRotation + flips (from the logs)
- **Arms:** `PVT_VANILLA_3X_FLIP`, `PVT_VANILLA`, `S3LMUP`, `S3`; seeds 1-6
- **Primary metric:** five-set mean Dice, paired. **Checkpoint:** oracle: best five-set epoch (supervisor rule, D15), scored every epoch (299 evaluations)
- **Compute:** three times the epochs of vanilla, at batch 8
- **Report:** [FLIP_BASELINE_1288.md](../../research/reports/FLIP_BASELINE_1288.md)
- **Launcher:** not recorded (no run_1288.sh stage; each log carries its recipe)
- **Raw evidence:** `evidence/logs/logs_PVT_VANILLA_3X_FLIP_s*.txt`, `evidence/runs/s3_vs_flip3x_summary.txt` (per-run rows: [runs.tsv](../artifacts/runs.tsv))
- **Commits:** implementation not recorded; results f906a2f5e (logs added 2026-12-10)
- **Related:** [EXP-15](EXP-15.md), [EXP-16](EXP-16.md), [EXP-17](EXP-17.md)

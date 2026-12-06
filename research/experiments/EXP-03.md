---
type: experiment
id: EXP-03
title: "Rotation-and-flip augmentation baseline"
description: "2026-11-27: \"Against vanilla, the augmentation does not raise the five-set mean: -0.0011 [-0.0039, +0.0017], 2/6 seeds\"; \"FCT, trained 99 epochs, beats this baseline on ..."
date: 2026-11-27
status: "complete, logs missing"
hypothesis: "Stock orientation augmentation (rotation within ±90° plus flips) is the fair augmentation baseline for FCT."
preregistered: "no"
host: "Polyp-PVT (PVT-v2-b2), AdamW 1e-4, batch 16, 99 epochs (run name says 3x epochs; not checked)"
training_split: "1,288 re-annotated images"
experiment_arms: [PVT_VANILLA_3X_FLIP, PVT_VANILLA, S3LMUP, S3]
seeds: "1-6"
primary_metric: "five-set mean Dice, paired"
checkpoint_selection: "not checked (logs not in the repo)"
compute_matching: "not checked"
implementation_commit: "not recorded"
result_commit: "not recorded"
launcher: "not recorded (logs and stage missing)"
result_report: research/reports/FLIP_BASELINE_1288.md
report_sha: e4cf504ca275d961b47b1462ac2d8eecdfbe5e83
raw_evidence: [evidence/runs/s3_vs_flip3x_summary.txt]
verdict: "\"Against vanilla, the augmentation does not raise the five-set mean: -0.0011 [-0.0039, +0.0017], 2/6 seeds\"; \"FCT, trained 99 epochs, beats this baseline on the five-set mean: +0.0063 [+0.0011, +0.0115]\". Confounded by rotations; superseded as a flip baseline by EXP-15 to EXP-17."
supersedes: "none"
related_experiments: [EXP-15, EXP-16, EXP-17]
---

# EXP-03 Rotation-and-flip augmentation baseline

**Verdict (quoted from the report):** "Against vanilla, the augmentation does not raise the five-set mean: -0.0011 [-0.0039, +0.0017], 2/6 seeds"; "FCT, trained 99 epochs, beats this baseline on the five-set mean: +0.0063 [+0.0011, +0.0115]". Confounded by rotations; superseded as a flip baseline by EXP-15 to EXP-17.

- **Hypothesis:** Stock orientation augmentation (rotation within ±90° plus flips) is the fair augmentation baseline for FCT.
- **Pre-registered:** no
- **Network and recipe:** Polyp-PVT (PVT-v2-b2), AdamW 1e-4, batch 16, 99 epochs (run name says 3x epochs; not checked)
- **Arms:** `PVT_VANILLA_3X_FLIP`, `PVT_VANILLA`, `S3LMUP`, `S3`; seeds 1-6
- **Primary metric:** five-set mean Dice, paired. **Checkpoint:** not checked (logs not in the repo)
- **Compute:** not checked
- **Report:** [FLIP_BASELINE_1288.md](../../research/reports/FLIP_BASELINE_1288.md)
- **Launcher:** not recorded (logs and stage missing)
- **Raw evidence:** `evidence/runs/s3_vs_flip3x_summary.txt` (per-run rows: [runs.tsv](../artifacts/runs.tsv))
- **Commits:** implementation not recorded; results not recorded
- **Related:** [EXP-15](EXP-15.md), [EXP-16](EXP-16.md), [EXP-17](EXP-17.md)

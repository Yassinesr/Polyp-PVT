---
type: experiment
id: EXP-21
title: "Rotation-and-flip baseline at FCT's batch (batch 16, AMP)"
description: "2026-12-15: \"At FCT's batch and precision, rotation-and-flip augmentation still does not beat vanilla (-0.0009, 2/6 seeds), and FCT beats it on every seed (+0.0061, ..."
date: 2026-12-15
status: "complete (training-script scores; official scores pending)"
hypothesis: "The rotation-and-flip baseline (EXP-03) lost to FCT because it ran at batch 8 without AMP."
preregistered: "no"
host: "Polyp-PVT (PVT-v2-b2), AdamW 1e-4 constant, batch 16, AMP, 298 epochs (297 run), with RandomRotation + flips"
training_split: "1,288 re-annotated images"
experiment_arms: [PVT_VANILLA_3X_FLIP16, PVT_VANILLA, PVT_VANILLA_3X_FLIP, S3, S3LMUP]
seeds: "1-6"
primary_metric: "five-set mean Dice, paired (training-script scores; official pending)"
checkpoint_selection: "oracle: best five-set epoch (supervisor rule, D15), scored every 3rd epoch (99 evaluations)"
compute_matching: "three times vanilla's epochs; as many evaluations as FCT"
implementation_commit: "n/a (stock --orientation_aug 1)"
result_commit: "b987f725a"
launcher: "by hand on GPU 0 (no launcher stage)"
result_report: research/reports/FLIP_BASELINE_B16_1288.md
report_sha: 4950b03e9dabebd9cb5687b451f9a2b70c54c78b
raw_evidence: [evidence/logs/logs_PVT_VANILLA_3X_FLIP16_s*.txt]
verdict: "\"At FCT's batch and precision, rotation-and-flip augmentation still does not beat vanilla (-0.0009, 2/6 seeds), and FCT beats it on every seed (+0.0061, 6/6), on the training script's five-set scores; the official numbers are pending.\""
supersedes: "none"
related_experiments: [EXP-03, EXP-16]
---

# EXP-21 Rotation-and-flip baseline at FCT's batch (batch 16, AMP)

**Verdict (quoted from the report):** "At FCT's batch and precision, rotation-and-flip augmentation still does not beat vanilla (-0.0009, 2/6 seeds), and FCT beats it on every seed (+0.0061, 6/6), on the training script's five-set scores; the official numbers are pending."

- **Hypothesis:** The rotation-and-flip baseline (EXP-03) lost to FCT because it ran at batch 8 without AMP.
- **Pre-registered:** no
- **Network and recipe:** Polyp-PVT (PVT-v2-b2), AdamW 1e-4 constant, batch 16, AMP, 298 epochs (297 run), with RandomRotation + flips
- **Arms:** `PVT_VANILLA_3X_FLIP16`, `PVT_VANILLA`, `PVT_VANILLA_3X_FLIP`, `S3`, `S3LMUP`; seeds 1-6
- **Primary metric:** five-set mean Dice, paired (training-script scores; official pending). **Checkpoint:** oracle: best five-set epoch (supervisor rule, D15), scored every 3rd epoch (99 evaluations)
- **Compute:** three times vanilla's epochs; as many evaluations as FCT
- **Report:** [FLIP_BASELINE_B16_1288.md](../../research/reports/FLIP_BASELINE_B16_1288.md)
- **Launcher:** by hand on GPU 0 (no launcher stage)
- **Raw evidence:** `evidence/logs/logs_PVT_VANILLA_3X_FLIP16_s*.txt` (per-run rows: [runs.tsv](../artifacts/runs.tsv))
- **Commits:** implementation n/a (stock --orientation_aug 1); results b987f725a
- **Related:** [EXP-03](EXP-03.md), [EXP-16](EXP-16.md)

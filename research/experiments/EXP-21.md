---
type: experiment
id: EXP-21
title: "Rotation-and-flip baseline at FCT's batch (batch 16, AMP)"
description: "2026-12-15: \"At FCT's batch and precision, rotation-and-flip augmentation does not beat vanilla on the five-set mean (-0.0008 [-0.0029, +0.0012], 2/6 seeds): it gains ..."
date: 2026-12-15
status: "complete"
hypothesis: "The rotation-and-flip baseline (EXP-03) lost to FCT because it ran at batch 8 without AMP."
preregistered: "no"
host: "Polyp-PVT (PVT-v2-b2), AdamW 1e-4 constant, batch 16, AMP, 298 epochs (297 run), with RandomRotation + flips"
training_split: "1,288 of the 1,450 images of the usual training split"
experiment_arms: [PVT_VANILLA_3X_FLIP16, PVT_VANILLA, PVT_VANILLA_3X_FLIP, S3, S3LMUP]
seeds: "1-6"
primary_metric: "five-set mean Dice, paired (official eval_dice)"
checkpoint_selection: "oracle: best five-set epoch (supervisor rule, D15), scored every 3rd epoch (99 evaluations)"
compute_matching: "three times vanilla's epochs; as many evaluations as FCT"
implementation_commit: "n/a (stock --orientation_aug 1)"
result_commit: "b987f725a"
launcher: "by hand on GPU 0 (no launcher stage)"
result_report: research/reports/FLIP_BASELINE_B16_1288.md
report_sha: f347678dbe968fbc872b5c1c91b5fa08420871d6
raw_evidence: [evidence/logs/logs_PVT_VANILLA_3X_FLIP16_s*.txt]
verdict: "\"At FCT's batch and precision, rotation-and-flip augmentation does not beat vanilla on the five-set mean (-0.0008 [-0.0029, +0.0012], 2/6 seeds): it gains on ETIS (+0.0200, 6/6) and loses on ColonDB, Kvasir and CVC-300. FCT beats it on the five-set mean by +0.0060 [+0.0017, +0.0104] (p 0.017, permutation 0.009, 6/6 seeds), on Kvasir and ColonDB; on ETIS the augmentation is ahead of FCT by 0.0035 (1/6, interval includes 0). Its masks change less under a flip than FCT's (6.9% vs 7.5%).\""
supersedes: "none"
related_experiments: [EXP-03, EXP-16]
---

# EXP-21 Rotation-and-flip baseline at FCT's batch (batch 16, AMP)

**Verdict (quoted from the report):** "At FCT's batch and precision, rotation-and-flip augmentation does not beat vanilla on the five-set mean (-0.0008 [-0.0029, +0.0012], 2/6 seeds): it gains on ETIS (+0.0200, 6/6) and loses on ColonDB, Kvasir and CVC-300. FCT beats it on the five-set mean by +0.0060 [+0.0017, +0.0104] (p 0.017, permutation 0.009, 6/6 seeds), on Kvasir and ColonDB; on ETIS the augmentation is ahead of FCT by 0.0035 (1/6, interval includes 0). Its masks change less under a flip than FCT's (6.9% vs 7.5%)."

- **Hypothesis:** The rotation-and-flip baseline (EXP-03) lost to FCT because it ran at batch 8 without AMP.
- **Pre-registered:** no
- **Network and recipe:** Polyp-PVT (PVT-v2-b2), AdamW 1e-4 constant, batch 16, AMP, 298 epochs (297 run), with RandomRotation + flips
- **Arms:** `PVT_VANILLA_3X_FLIP16`, `PVT_VANILLA`, `PVT_VANILLA_3X_FLIP`, `S3`, `S3LMUP`; seeds 1-6
- **Primary metric:** five-set mean Dice, paired (official eval_dice). **Checkpoint:** oracle: best five-set epoch (supervisor rule, D15), scored every 3rd epoch (99 evaluations)
- **Compute:** three times vanilla's epochs; as many evaluations as FCT
- **Report:** [FLIP_BASELINE_B16_1288.md](../../research/reports/FLIP_BASELINE_B16_1288.md)
- **Launcher:** by hand on GPU 0 (no launcher stage)
- **Raw evidence:** `evidence/logs/logs_PVT_VANILLA_3X_FLIP16_s*.txt` (per-run rows: [runs.tsv](../artifacts/runs.tsv))
- **Commits:** implementation n/a (stock --orientation_aug 1); results b987f725a
- **Related:** [EXP-03](EXP-03.md), [EXP-16](EXP-16.md)

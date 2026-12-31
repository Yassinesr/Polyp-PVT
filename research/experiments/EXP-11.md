---
type: experiment
id: EXP-11
title: "Origin of the feature asymmetry (feature pull cancelled)"
description: "2026-12-02: \"Verdict: the feature pull is cancelled on both networks\"."
date: 2026-12-02
status: "complete"
hypothesis: "The middle-stage asymmetry is learned in training, not inherited from ImageNet."
preregistered: "yes, 1 Dec 13:40 UTC (kill and position rules in the script header; tracker D17)"
host: "ImageNet backbones and views-alone checkpoints (inference)"
training_split: "1,288 of the 1,450 images of the usual training split"
experiment_arms: [IMAGENET, S3, PRANETV2_S3]
seeds: "1-6"
primary_metric: "inherited share of non-remappable excess, stage 3"
checkpoint_selection: "each run's oracle checkpoint"
compute_matching: "n/a (inference)"
implementation_commit: "4bab094c7"
result_commit: "25475cc3d"
launcher: "feature_flip_gap.py --imagenet"
result_report: research/reports/FEATURE_ORIGIN_1288.md
report_sha: 81fe8699b1368e68a4a61618ec1461227b954018
raw_evidence: [evidence/runs/feature_origin_pvt.txt, evidence/runs/feature_origin_pranetv2.txt, evidence/tables/feature_origin.tsv]
verdict: "\"Verdict: the feature pull is cancelled on both networks\"."
supersedes: "EXP-10 (its GO is overruled)"
related_experiments: [EXP-10]
---

# EXP-11 Origin of the feature asymmetry (feature pull cancelled)

**Verdict (quoted from the report):** "Verdict: the feature pull is cancelled on both networks".

- **Hypothesis:** The middle-stage asymmetry is learned in training, not inherited from ImageNet.
- **Pre-registered:** yes, 1 Dec 13:40 UTC (kill and position rules in the script header; tracker D17)
- **Network and recipe:** ImageNet backbones and views-alone checkpoints (inference)
- **Arms:** `IMAGENET`, `S3`, `PRANETV2_S3`; seeds 1-6
- **Primary metric:** inherited share of non-remappable excess, stage 3. **Checkpoint:** each run's oracle checkpoint
- **Compute:** n/a (inference)
- **Report:** [FEATURE_ORIGIN_1288.md](../../research/reports/FEATURE_ORIGIN_1288.md)
- **Launcher:** feature_flip_gap.py --imagenet
- **Raw evidence:** `evidence/runs/feature_origin_pvt.txt`, `evidence/runs/feature_origin_pranetv2.txt`, `evidence/tables/feature_origin.tsv` (per-run rows: [runs.tsv](../artifacts/runs.tsv))
- **Commits:** implementation 4bab094c7; results 25475cc3d
- **Related:** [EXP-10](EXP-10.md)
- **Supersedes:** EXP-10 (its GO is overruled)

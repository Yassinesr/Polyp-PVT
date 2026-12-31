---
type: experiment
id: EXP-10
title: "Feature flip gap: room for a feature-level pull"
description: "2026-12-01: \"Verdict: GO on both networks; clear on Polyp-PVT, marginal on PraNet-V2\"."
date: 2026-12-01
status: "complete"
hypothesis: "Middle backbone stages keep a flip asymmetry the output consistency does not remove (room for a feature pull)."
preregistered: "yes (rule in the feature_flip_gap.py header, c6dc104d7)"
host: "Polyp-PVT and PraNet-V2 checkpoints (inference)"
training_split: "1,288 of the 1,450 images of the usual training split"
experiment_arms: [PVT_VANILLA, S3, S3LMUP, PRANETV2_VANILLA, PRANETV2_S3, PRANETV2_S3LMUP]
seeds: "1-6"
primary_metric: "per-stage gap and map gap against mirror-averaged floors"
checkpoint_selection: "each run's oracle checkpoint"
compute_matching: "n/a (inference)"
implementation_commit: "c6dc104d7"
result_commit: "59901aed6"
launcher: "feature_flip_gap.py"
result_report: research/reports/FEATURE_FLIP_GAP_1288.md
report_sha: c2498b85addbff4476fe51c921c903f54258bbff
raw_evidence: [evidence/runs/feature_flip_gap_pvt.txt, evidence/runs/feature_flip_gap_pranetv2.txt, evidence/tables/feature_flip_gap.tsv]
verdict: "\"Verdict: GO on both networks; clear on Polyp-PVT, marginal on PraNet-V2\"."
supersedes: "none"
related_experiments: [EXP-11]
---

# EXP-10 Feature flip gap: room for a feature-level pull

**Verdict (quoted from the report):** "Verdict: GO on both networks; clear on Polyp-PVT, marginal on PraNet-V2".

- **Hypothesis:** Middle backbone stages keep a flip asymmetry the output consistency does not remove (room for a feature pull).
- **Pre-registered:** yes (rule in the feature_flip_gap.py header, c6dc104d7)
- **Network and recipe:** Polyp-PVT and PraNet-V2 checkpoints (inference)
- **Arms:** `PVT_VANILLA`, `S3`, `S3LMUP`, `PRANETV2_VANILLA`, `PRANETV2_S3`, `PRANETV2_S3LMUP`; seeds 1-6
- **Primary metric:** per-stage gap and map gap against mirror-averaged floors. **Checkpoint:** each run's oracle checkpoint
- **Compute:** n/a (inference)
- **Report:** [FEATURE_FLIP_GAP_1288.md](../../research/reports/FEATURE_FLIP_GAP_1288.md)
- **Launcher:** feature_flip_gap.py
- **Raw evidence:** `evidence/runs/feature_flip_gap_pvt.txt`, `evidence/runs/feature_flip_gap_pranetv2.txt`, `evidence/tables/feature_flip_gap.tsv` (per-run rows: [runs.tsv](../artifacts/runs.tsv))
- **Commits:** implementation c6dc104d7; results 59901aed6
- **Related:** [EXP-11](EXP-11.md)

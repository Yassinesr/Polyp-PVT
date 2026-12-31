---
type: experiment
id: EXP-13
title: "Gradient similarity of flipped views (sharpness step)"
description: "2026-12-02: \"Result: DROP\". \"No training run is spent on it.\""
date: 2026-12-02
status: "complete"
hypothesis: "Flipped views give gradients alike enough (r ≥ 0.5) for a cross-view sharpness step to be worth a run."
preregistered: "yes (rule in grad_cos_check.py's header)"
host: "PraNet-V2 (Res2Net-50), Adam 1e-4, batch 8, 29 epochs (checkpoints)"
training_split: "1,288 of the 1,450 images of the usual training split"
experiment_arms: [PRANETV2_S3]
seeds: "1-6"
primary_metric: "r = (cos(up, flip) − cos(up, other)) / (1 − cos(up, other))"
checkpoint_selection: "init and last.pth"
compute_matching: "n/a"
implementation_commit: "not recorded"
result_commit: "not recorded"
launcher: "grad_cos_check.py"
result_report: research/reports/GRAD_COS_1288.md
report_sha: f78f919566b8c409935e36ed26d195a9c8644da1
raw_evidence: [evidence/runs/grad_cos.tsv, evidence/runs/grad_cos_pranetv2.txt]
verdict: "\"Result: DROP\". \"No training run is spent on it.\""
supersedes: "none"
related_experiments: [EXP-14]
---

# EXP-13 Gradient similarity of flipped views (sharpness step)

**Verdict (quoted from the report):** "Result: DROP". "No training run is spent on it."

- **Hypothesis:** Flipped views give gradients alike enough (r ≥ 0.5) for a cross-view sharpness step to be worth a run.
- **Pre-registered:** yes (rule in grad_cos_check.py's header)
- **Network and recipe:** PraNet-V2 (Res2Net-50), Adam 1e-4, batch 8, 29 epochs (checkpoints)
- **Arms:** `PRANETV2_S3`; seeds 1-6
- **Primary metric:** r = (cos(up, flip) − cos(up, other)) / (1 − cos(up, other)). **Checkpoint:** init and last.pth
- **Compute:** n/a
- **Report:** [GRAD_COS_1288.md](../../research/reports/GRAD_COS_1288.md)
- **Launcher:** grad_cos_check.py
- **Raw evidence:** `evidence/runs/grad_cos.tsv`, `evidence/runs/grad_cos_pranetv2.txt` (per-run rows: [runs.tsv](../artifacts/runs.tsv))
- **Commits:** implementation not recorded; results not recorded
- **Related:** [EXP-14](EXP-14.md)

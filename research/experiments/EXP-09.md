---
type: experiment
id: EXP-09
title: "PraNet-V2: three views alone (planned test of the consistency)"
description: "2026-11-30: \"The planned test is not met. FCT minus views alone is +0.0018 [−0.0032, +0.0067] on the five-set mean (p 0.402, permutation p 0.610, 4/6 seeds).\""
date: 2026-11-30
status: "complete"
hypothesis: "On PraNet-V2 the consistency adds Dice beyond the three supervised views (FCT − views alone > 0)."
preregistered: "yes, 30 Nov (header of run_pranetv2_views.sh, ede876b9f)"
host: "PraNet-V2 (Res2Net-50), Adam 1e-4, batch 8, 29 epochs"
training_split: "1,288 of the 1,450 images of the usual training split"
experiment_arms: [PRANETV2_S3, PRANETV2_S3LMUP, PRANETV2_VANILLA]
seeds: "1-6"
primary_metric: "five-set mean Dice, paired"
checkpoint_selection: "oracle: best five-set epoch (supervisor rule, D15)"
compute_matching: "views and FCT matched"
implementation_commit: "ede876b9f"
result_commit: "75f4f4727"
launcher: "run_pranetv2_views.sh"
result_report: research/reports/PRANETV2_VIEWS_1288.md
report_sha: 21f39c3dde377c1418811c91cdf79979d77baaa5
raw_evidence: [evidence/logs/logs_PRANETV2_S3_s*.txt, evidence/logs/logs_PRANETV2_S3LMUP_s*.txt, evidence/logs/logs_PRANETV2_VANILLA_s*.txt, evidence/runs/pranetv2_views_summary.txt, evidence/runs/seeds_pranetv2.out, evidence/runs/pranetv2_views_polypgen_summary.txt]
verdict: "\"The planned test is not met. FCT minus views alone is +0.0018 [−0.0032, +0.0067] on the five-set mean (p 0.402, permutation p 0.610, 4/6 seeds).\""
supersedes: "none"
related_experiments: [EXP-01, EXP-15]
---

# EXP-09 PraNet-V2: three views alone (planned test of the consistency)

**Verdict (quoted from the report):** "The planned test is not met. FCT minus views alone is +0.0018 [−0.0032, +0.0067] on the five-set mean (p 0.402, permutation p 0.610, 4/6 seeds)."

- **Hypothesis:** On PraNet-V2 the consistency adds Dice beyond the three supervised views (FCT − views alone > 0).
- **Pre-registered:** yes, 30 Nov (header of run_pranetv2_views.sh, ede876b9f)
- **Network and recipe:** PraNet-V2 (Res2Net-50), Adam 1e-4, batch 8, 29 epochs
- **Arms:** `PRANETV2_S3`, `PRANETV2_S3LMUP`, `PRANETV2_VANILLA`; seeds 1-6
- **Primary metric:** five-set mean Dice, paired. **Checkpoint:** oracle: best five-set epoch (supervisor rule, D15)
- **Compute:** views and FCT matched
- **Report:** [PRANETV2_VIEWS_1288.md](../../research/reports/PRANETV2_VIEWS_1288.md)
- **Launcher:** run_pranetv2_views.sh
- **Raw evidence:** `evidence/logs/logs_PRANETV2_S3_s*.txt`, `evidence/logs/logs_PRANETV2_S3LMUP_s*.txt`, `evidence/logs/logs_PRANETV2_VANILLA_s*.txt`, `evidence/runs/pranetv2_views_summary.txt`, `evidence/runs/seeds_pranetv2.out`, `evidence/runs/pranetv2_views_polypgen_summary.txt` (per-run rows: [runs.tsv](../artifacts/runs.tsv))
- **Commits:** implementation ede876b9f; results 75f4f4727
- **Related:** [EXP-01](EXP-01.md), [EXP-15](EXP-15.md)

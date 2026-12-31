---
type: experiment
id: EXP-18
title: "Single-seed pilots (October-November)"
description: "2026-11-13: None: single runs cannot support a claim. Their per-run scores are in research/artifacts/runs.tsv."
date: 2026-11-13
status: "exploratory, n = 1, no verdict"
hypothesis: "Pilot variants of FCT (gates, error weights, plain consistency, weight 0.5 or 2, the 1,450 split)."
preregistered: "no"
host: "Polyp-PVT (PVT-v2-b2), AdamW 1e-4, batch 16, 99 epochs"
training_split: "1,288 of the 1,450 images of the usual training split"
experiment_arms: [S3F, S3F_EMA, S3GATE, S3BGATE, S3ERR, S3W05, S3W05_1450, S3W2, S3_r2, S3SIGY]
seeds: "1 (S3SIGY: 2; S3_r2 stopped after 2 evaluations)"
primary_metric: "logged five-set mean only"
checkpoint_selection: "oracle: best five-set epoch (supervisor rule, D15)"
compute_matching: "varies"
implementation_commit: "not recorded"
result_commit: "not recorded"
launcher: "run_1288.sh, run_fct_v2.sh, run_final_1450.sh, run_aug_arms.sh"
result_report: research/history/STORY.md
report_sha: 2cffd0a4a15f4c575ef319635847c40476f8b233
raw_evidence: [evidence/logs/logs_S3F.txt, evidence/logs/logs_S3F_EMA.txt, evidence/logs/logs_S3GATE_s1.txt, evidence/logs/logs_S3BGATE_s1.txt, evidence/logs/logs_S3ERR.txt, evidence/logs/logs_S3W05.txt, evidence/logs/logs_S3W05_1450.txt, evidence/logs/logs_S3W2.txt, evidence/logs/logs_S3_r2.txt, evidence/logs/logs_S3SIGY*.txt]
verdict: "None: single runs cannot support a claim. Their per-run scores are in research/artifacts/runs.tsv."
supersedes: "none"
related_experiments: [EXP-01]
---

# EXP-18 Single-seed pilots (October-November)

**Verdict (quoted from the report):** None: single runs cannot support a claim. Their per-run scores are in research/artifacts/runs.tsv.

- **Hypothesis:** Pilot variants of FCT (gates, error weights, plain consistency, weight 0.5 or 2, the 1,450 split).
- **Pre-registered:** no
- **Network and recipe:** Polyp-PVT (PVT-v2-b2), AdamW 1e-4, batch 16, 99 epochs
- **Arms:** `S3F`, `S3F_EMA`, `S3GATE`, `S3BGATE`, `S3ERR`, `S3W05`, `S3W05_1450`, `S3W2`, `S3_r2`, `S3SIGY`; seeds 1 (S3SIGY: 2; S3_r2 stopped after 2 evaluations)
- **Primary metric:** logged five-set mean only. **Checkpoint:** oracle: best five-set epoch (supervisor rule, D15)
- **Compute:** varies
- **Report:** [STORY.md](../../research/history/STORY.md)
- **Launcher:** run_1288.sh, run_fct_v2.sh, run_final_1450.sh, run_aug_arms.sh
- **Raw evidence:** `evidence/logs/logs_S3F.txt`, `evidence/logs/logs_S3F_EMA.txt`, `evidence/logs/logs_S3GATE_s1.txt`, `evidence/logs/logs_S3BGATE_s1.txt`, `evidence/logs/logs_S3ERR.txt`, `evidence/logs/logs_S3W05.txt`, `evidence/logs/logs_S3W05_1450.txt`, `evidence/logs/logs_S3W2.txt`, `evidence/logs/logs_S3_r2.txt`, `evidence/logs/logs_S3SIGY*.txt` (per-run rows: [runs.tsv](../artifacts/runs.tsv))
- **Commits:** implementation not recorded; results not recorded
- **Related:** [EXP-01](EXP-01.md)

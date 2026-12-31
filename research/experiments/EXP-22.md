---
type: experiment
id: EXP-22
title: "Unweighted consistency on FCT's λ grid"
description: "2026-12-18: \"Unweighted consistency improves with λ: at λ = 2 it reaches 0.8706, +0.0014 over the three views (4/6) and -0.0002 against FCT (FCT ahead on 5/6 seeds); ..."
date: 2026-12-18
status: "complete"
hypothesis: "Unweighted consistency sat at the three views only because its λ (0.5) was never tuned."
preregistered: "yes, 15 Dec (DEC-29, before any run)"
host: "Polyp-PVT (PVT-v2-b2), AdamW 1e-4, batch 16, 99 epochs"
training_split: "1,288 of the 1,450 images of the usual training split"
experiment_arms: [S3FUP_L10, S3FUP_L20, S3FUP, S3, S3LMUP]
seeds: "1-6"
primary_metric: "five-set mean Dice, paired"
checkpoint_selection: "oracle: best five-set epoch (supervisor rule, D15)"
compute_matching: "same as FCT"
implementation_commit: "709740a6f"
result_commit: "c6356bb66"
launcher: "run_consistency.sh unweighted"
result_report: research/reports/CONSISTENCY_FOLLOWUPS_1288.md
report_sha: bad2aa46575817f029fc7940370a5cdd78c4aab5
raw_evidence: [evidence/logs/logs_S3FUP_L10_s*.txt, evidence/logs/logs_S3FUP_L20_s*.txt]
verdict: "\"Unweighted consistency improves with λ: at λ = 2 it reaches 0.8706, +0.0014 over the three views (4/6) and -0.0002 against FCT (FCT ahead on 5/6 seeds); Table 3's unweighted row reports λ = 2. Because the best unweighted λ is above the three views, the focal-consistency step is not run.\""
supersedes: "none"
related_experiments: [EXP-01, EXP-04]
---

# EXP-22 Unweighted consistency on FCT's λ grid

**Verdict (quoted from the report):** "Unweighted consistency improves with λ: at λ = 2 it reaches 0.8706, +0.0014 over the three views (4/6) and -0.0002 against FCT (FCT ahead on 5/6 seeds); Table 3's unweighted row reports λ = 2. Because the best unweighted λ is above the three views, the focal-consistency step is not run."

- **Hypothesis:** Unweighted consistency sat at the three views only because its λ (0.5) was never tuned.
- **Pre-registered:** yes, 15 Dec (DEC-29, before any run)
- **Network and recipe:** Polyp-PVT (PVT-v2-b2), AdamW 1e-4, batch 16, 99 epochs
- **Arms:** `S3FUP_L10`, `S3FUP_L20`, `S3FUP`, `S3`, `S3LMUP`; seeds 1-6
- **Primary metric:** five-set mean Dice, paired. **Checkpoint:** oracle: best five-set epoch (supervisor rule, D15)
- **Compute:** same as FCT
- **Report:** [CONSISTENCY_FOLLOWUPS_1288.md](../../research/reports/CONSISTENCY_FOLLOWUPS_1288.md)
- **Launcher:** run_consistency.sh unweighted
- **Raw evidence:** `evidence/logs/logs_S3FUP_L10_s*.txt`, `evidence/logs/logs_S3FUP_L20_s*.txt` (per-run rows: [runs.tsv](../artifacts/runs.tsv))
- **Commits:** implementation 709740a6f; results c6356bb66
- **Related:** [EXP-01](EXP-01.md), [EXP-04](EXP-04.md)

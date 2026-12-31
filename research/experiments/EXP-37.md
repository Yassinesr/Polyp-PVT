---
type: experiment
id: EXP-37
title: "Can more flips replace consistency? Part 1, equal training cost"
description: "2026-12-31: \"At FCT's training cost, plain flips stop short of FCT's orientation index on both networks: by 1.63 points [0.96, 2.30] on Polyp-PVT (6/6 seeds) and by ..."
date: 2026-12-31
status: "complete"
hypothesis: "At equal training cost, plain flips keep a higher orientation index than FCT."
preregistered: "yes, 29 Dec (DEC-40, 43933e3ed, before any run)"
host: "Polyp-PVT, PraNet-V2"
training_split: "1,288 of the 1,450 images of the usual training split"
experiment_arms: [PVT_FLIP1, PVT_FLIP3X, S3, S3FUP_L80, PRANETV2_FLIP1, PRANETV2_FLIP3, PRANETV2_S3, PRANETV2_S3FUP_L80, PRANETV2_S3FUP_L160, PRANETV2_S3FUP_L320]
seeds: "1-6 (lambda 16: 1-3)"
primary_metric: "orientation index, five-set mean, paired by seed"
checkpoint_selection: "oracle: best five-set epoch (supervisor rule, D15); lambda on PraNet-V2 on 162 held-out validation images"
compute_matching: "3x (flips), 3.3x (FCT)"
implementation_commit: "43933e3ed"
result_commit: "17b5129e3"
launcher: "run_ceiling.sh"
result_report: research/reports/CEILING_1288.md
report_sha: 018430732049cc7357724a7e86c2be4eb0e17658
raw_evidence: [evidence/tables/ceiling.tsv, evidence/tables/ceiling_val.tsv, evidence/runs/ceiling_analysis.txt, evidence/logs/logs_PVT_FLIP3X_s*.txt, evidence/logs/logs_PRANETV2_S3FUP_L320_s*.txt]
verdict: "\"At FCT's training cost, plain flips stop short of FCT's orientation index on both networks: by 1.63 points [0.96, 2.30] on Polyp-PVT (6/6 seeds) and by 1.19 [0.39, 2.00] on PraNet-V2 (6/6), where FCT's strength was chosen on held-out validation images (lambda 32). FCT's Dice is not lower on either. Three times the flips barely move Polyp-PVT's index (8.03 to 7.88).\""
supersedes: "none"
related_experiments: [EXP-35, EXP-17]
---

# EXP-37 Can more flips replace consistency? Part 1, equal training cost

**Verdict (quoted from the report):** "At FCT's training cost, plain flips stop short of FCT's orientation index on both networks: by 1.63 points [0.96, 2.30] on Polyp-PVT (6/6 seeds) and by 1.19 [0.39, 2.00] on PraNet-V2 (6/6), where FCT's strength was chosen on held-out validation images (lambda 32). FCT's Dice is not lower on either. Three times the flips barely move Polyp-PVT's index (8.03 to 7.88)."

- **Hypothesis:** At equal training cost, plain flips keep a higher orientation index than FCT.
- **Pre-registered:** yes, 29 Dec (DEC-40, 43933e3ed, before any run)
- **Network and recipe:** Polyp-PVT, PraNet-V2
- **Arms:** `PVT_FLIP1`, `PVT_FLIP3X`, `S3`, `S3FUP_L80`, `PRANETV2_FLIP1`, `PRANETV2_FLIP3`, `PRANETV2_S3`, `PRANETV2_S3FUP_L80`, `PRANETV2_S3FUP_L160`, `PRANETV2_S3FUP_L320`; seeds 1-6 (lambda 16: 1-3)
- **Primary metric:** orientation index, five-set mean, paired by seed. **Checkpoint:** oracle: best five-set epoch (supervisor rule, D15); lambda on PraNet-V2 on 162 held-out validation images
- **Compute:** 3x (flips), 3.3x (FCT)
- **Report:** [CEILING_1288.md](../../research/reports/CEILING_1288.md)
- **Launcher:** run_ceiling.sh
- **Raw evidence:** `evidence/tables/ceiling.tsv`, `evidence/tables/ceiling_val.tsv`, `evidence/runs/ceiling_analysis.txt`, `evidence/logs/logs_PVT_FLIP3X_s*.txt`, `evidence/logs/logs_PRANETV2_S3FUP_L320_s*.txt` (per-run rows: [runs.tsv](../artifacts/runs.tsv))
- **Commits:** implementation 43933e3ed; results 17b5129e3
- **Related:** [EXP-35](EXP-35.md), [EXP-17](EXP-17.md)

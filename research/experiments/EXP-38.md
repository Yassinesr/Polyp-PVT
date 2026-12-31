---
type: experiment
id: EXP-38
title: "Final scores: FCT at lambda 32 on PraNet-V2, equal-cost flips on Polyp-PVT"
description: "2026-12-31: \"PraNet-V2's FCT at lambda 32 beats vanilla on PolypGen (+2.26 [0.86, 3.65], 5/6) and on the five sets (+2.17 [0.90, 3.44], 6/6). Against flips at equal ..."
date: 2026-12-31
status: "complete"
hypothesis: "FCT gains Dice over vanilla on PolypGen with PraNet-V2 at lambda 32, and does not lose Dice to equal-cost flips."
preregistered: "comparisons fixed 31 Dec (DEC-41, 3eb4d4fbb, before scoring)"
host: "Polyp-PVT, PraNet-V2 (inference only)"
training_split: "1,288 of the 1,450 images of the usual training split"
experiment_arms: [PVT_VANILLA, PVT_FLIP1, PVT_FLIP3X, S3, S3FUP_L80, PRANETV2_VANILLA, PRANETV2_FLIP1, PRANETV2_FLIP3, PRANETV2_S3, PRANETV2_S3FUP_L80, PRANETV2_S3FUP_L320]
seeds: "1-6"
primary_metric: "meanDic, PolypGen pooled and five-set mean, paired by seed"
checkpoint_selection: "oracle: best five-set epoch (supervisor rule, D15); PolypGen used for no choice"
compute_matching: "n/a (inference)"
implementation_commit: "3eb4d4fbb"
result_commit: "b9cfde054"
launcher: "run_final_scores.sh"
result_report: research/reports/FINAL_SCORES_1288.md
report_sha: 69c9e60dd52fcd30c61d944211b6ba3c0506f9f3
raw_evidence: [evidence/runs/final_bias.txt, evidence/tables/cause_final.tsv, evidence/tables/cause_pairs_final.tsv, evidence/tables/orient_gap_final.tsv]
verdict: "\"PraNet-V2's FCT at lambda 32 beats vanilla on PolypGen (+2.26 [0.86, 3.65], 5/6) and on the five sets (+2.17 [0.90, 3.44], 6/6). Against flips at equal cost, FCT's five-set Dice is higher on Polyp-PVT (+0.50 [0.02, 0.99], 5/6) and not shown on PraNet-V2 (+0.22 [-0.53, 0.97]).\""
supersedes: "none"
related_experiments: [EXP-37, EXP-35]
---

# EXP-38 Final scores: FCT at lambda 32 on PraNet-V2, equal-cost flips on Polyp-PVT

**Verdict (quoted from the report):** "PraNet-V2's FCT at lambda 32 beats vanilla on PolypGen (+2.26 [0.86, 3.65], 5/6) and on the five sets (+2.17 [0.90, 3.44], 6/6). Against flips at equal cost, FCT's five-set Dice is higher on Polyp-PVT (+0.50 [0.02, 0.99], 5/6) and not shown on PraNet-V2 (+0.22 [-0.53, 0.97])."

- **Hypothesis:** FCT gains Dice over vanilla on PolypGen with PraNet-V2 at lambda 32, and does not lose Dice to equal-cost flips.
- **Pre-registered:** comparisons fixed 31 Dec (DEC-41, 3eb4d4fbb, before scoring)
- **Network and recipe:** Polyp-PVT, PraNet-V2 (inference only)
- **Arms:** `PVT_VANILLA`, `PVT_FLIP1`, `PVT_FLIP3X`, `S3`, `S3FUP_L80`, `PRANETV2_VANILLA`, `PRANETV2_FLIP1`, `PRANETV2_FLIP3`, `PRANETV2_S3`, `PRANETV2_S3FUP_L80`, `PRANETV2_S3FUP_L320`; seeds 1-6
- **Primary metric:** meanDic, PolypGen pooled and five-set mean, paired by seed. **Checkpoint:** oracle: best five-set epoch (supervisor rule, D15); PolypGen used for no choice
- **Compute:** n/a (inference)
- **Report:** [FINAL_SCORES_1288.md](../../research/reports/FINAL_SCORES_1288.md)
- **Launcher:** run_final_scores.sh
- **Raw evidence:** `evidence/runs/final_bias.txt`, `evidence/tables/cause_final.tsv`, `evidence/tables/cause_pairs_final.tsv`, `evidence/tables/orient_gap_final.tsv` (per-run rows: [runs.tsv](../artifacts/runs.tsv))
- **Commits:** implementation 3eb4d4fbb; results b9cfde054
- **Related:** [EXP-37](EXP-37.md), [EXP-35](EXP-35.md)

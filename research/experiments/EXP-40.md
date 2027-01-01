---
type: experiment
id: EXP-40
title: "Polyp-PVT's lambda chosen on validation images, 0.5 to 32"
description: "2027-01-01: \"The rule picks lambda 8 for Polyp-PVT: at the last epoch it has the lowest index (2.02%), level with 16 (2.05%), and its Dice is within 0.5 points of the ..."
date: 2027-01-01
status: "complete"
hypothesis: "Lambda 8, first chosen on the test sets, is also the choice on held-out images."
preregistered: "rule fixed 31 Dec (DEC-43, bee4b3748; 16 and 32 added at 165619ac8, before any row)"
host: "Polyp-PVT"
training_split: "1,288 of the 1,450 images of the usual training split"
experiment_arms: [S3FUP, S3FUP_L10, S3FUP_L20, S3FUP_L40, S3FUP_L80, S3FUP_L160, S3FUP_L320]
seeds: "1-3"
primary_metric: "orientation index and Dice on 162 validation images"
checkpoint_selection: "last epoch (the rule); best five-set epoch for information"
compute_matching: "equal across strengths"
implementation_commit: "165619ac8"
result_commit: "e22b236ea"
launcher: "run_lambda_pvt.sh"
result_report: research/reports/LAMBDA_PVT_1288.md
report_sha: 1947f4e5bd224673beff1916bc8a646d7799842f
raw_evidence: [evidence/runs/lambda_pvt.txt, evidence/tables/lambda_pvt_val.tsv, evidence/tables/lambda_pvt_val_16.tsv, evidence/tables/lambda_pvt_val_32.tsv, evidence/tables/lambda_pvt_test_16.tsv, evidence/tables/lambda_pvt_test_32.tsv]
verdict: "\"The rule picks lambda 8 for Polyp-PVT: at the last epoch it has the lowest index (2.02%), level with 16 (2.05%), and its Dice is within 0.5 points of the best. At the best epoch, which the rule does not use, it would pick 32.\""
supersedes: "none"
related_experiments: [EXP-37, EXP-25]
---

# EXP-40 Polyp-PVT's lambda chosen on validation images, 0.5 to 32

**Verdict (quoted from the report):** "The rule picks lambda 8 for Polyp-PVT: at the last epoch it has the lowest index (2.02%), level with 16 (2.05%), and its Dice is within 0.5 points of the best. At the best epoch, which the rule does not use, it would pick 32."

- **Hypothesis:** Lambda 8, first chosen on the test sets, is also the choice on held-out images.
- **Pre-registered:** rule fixed 31 Dec (DEC-43, bee4b3748; 16 and 32 added at 165619ac8, before any row)
- **Network and recipe:** Polyp-PVT
- **Arms:** `S3FUP`, `S3FUP_L10`, `S3FUP_L20`, `S3FUP_L40`, `S3FUP_L80`, `S3FUP_L160`, `S3FUP_L320`; seeds 1-3
- **Primary metric:** orientation index and Dice on 162 validation images. **Checkpoint:** last epoch (the rule); best five-set epoch for information
- **Compute:** equal across strengths
- **Report:** [LAMBDA_PVT_1288.md](../../research/reports/LAMBDA_PVT_1288.md)
- **Launcher:** run_lambda_pvt.sh
- **Raw evidence:** `evidence/runs/lambda_pvt.txt`, `evidence/tables/lambda_pvt_val.tsv`, `evidence/tables/lambda_pvt_val_16.tsv`, `evidence/tables/lambda_pvt_val_32.tsv`, `evidence/tables/lambda_pvt_test_16.tsv`, `evidence/tables/lambda_pvt_test_32.tsv` (per-run rows: [runs.tsv](../artifacts/runs.tsv))
- **Commits:** implementation 165619ac8; results e22b236ea
- **Related:** [EXP-37](EXP-37.md), [EXP-25](EXP-25.md)

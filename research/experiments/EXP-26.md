---
type: experiment
id: EXP-26
title: "PraNet-V2 with the unweighted consistency (λ 8)"
description: "2026-12-21: \"The unweighted consistency at λ 8, transferred from Polyp-PVT, beats PraNet-V2 vanilla on every seed: 0.8245 against 0.8049, +0.0196 [+0.0124, +0.0268] (p ..."
date: 2026-12-21
status: "complete"
hypothesis: "The unweighted consistency, at the λ Polyp-PVT picked, gives PraNet-V2 the gain the weighted FCT did."
preregistered: "yes, 20 Dec (DEC-31; λ fixed by DEC-30 before any run)"
host: "PraNet-V2 (Res2Net-50), Adam 1e-4, batch 8, 29 epochs"
training_split: "1,288 of the 1,450 images of the usual training split"
experiment_arms: [PRANETV2_S3FUP_L80, PRANETV2_VANILLA, PRANETV2_S3LMUP]
seeds: "1-6"
primary_metric: "five-set mean Dice, paired (official eval_dice)"
checkpoint_selection: "oracle: best five-set epoch (supervisor rule, D15)"
compute_matching: "same as FCT"
implementation_commit: "4e15ca92d"
result_commit: "63dfcdbde"
launcher: "run_1288.sh pranetv2_s3fup"
result_report: research/reports/PRANETV2_UNWEIGHTED_1288.md
report_sha: 9bdb295c3e6a26a3fed2840f24aef15f53de17b9
raw_evidence: [evidence/logs/logs_PRANETV2_S3FUP_L80_s*.txt]
verdict: "\"The unweighted consistency at λ 8, transferred from Polyp-PVT, beats PraNet-V2 vanilla on every seed: 0.8245 against 0.8049, +0.0196 [+0.0124, +0.0268] (p 0.001, permutation 0.002, 6/6). It is level with the weighted FCT (+0.0028 [-0.0045, +0.0101], 3/6). Its masks change 9.8% under a flip, against 15.6% for vanilla.\""
supersedes: "none"
related_experiments: [EXP-09, EXP-25]
---

# EXP-26 PraNet-V2 with the unweighted consistency (λ 8)

**Verdict (quoted from the report):** "The unweighted consistency at λ 8, transferred from Polyp-PVT, beats PraNet-V2 vanilla on every seed: 0.8245 against 0.8049, +0.0196 [+0.0124, +0.0268] (p 0.001, permutation 0.002, 6/6). It is level with the weighted FCT (+0.0028 [-0.0045, +0.0101], 3/6). Its masks change 9.8% under a flip, against 15.6% for vanilla."

- **Hypothesis:** The unweighted consistency, at the λ Polyp-PVT picked, gives PraNet-V2 the gain the weighted FCT did.
- **Pre-registered:** yes, 20 Dec (DEC-31; λ fixed by DEC-30 before any run)
- **Network and recipe:** PraNet-V2 (Res2Net-50), Adam 1e-4, batch 8, 29 epochs
- **Arms:** `PRANETV2_S3FUP_L80`, `PRANETV2_VANILLA`, `PRANETV2_S3LMUP`; seeds 1-6
- **Primary metric:** five-set mean Dice, paired (official eval_dice). **Checkpoint:** oracle: best five-set epoch (supervisor rule, D15)
- **Compute:** same as FCT
- **Report:** [PRANETV2_UNWEIGHTED_1288.md](../../research/reports/PRANETV2_UNWEIGHTED_1288.md)
- **Launcher:** run_1288.sh pranetv2_s3fup
- **Raw evidence:** `evidence/logs/logs_PRANETV2_S3FUP_L80_s*.txt` (per-run rows: [runs.tsv](../artifacts/runs.tsv))
- **Commits:** implementation 4e15ca92d; results 63dfcdbde
- **Related:** [EXP-09](EXP-09.md), [EXP-25](EXP-25.md)

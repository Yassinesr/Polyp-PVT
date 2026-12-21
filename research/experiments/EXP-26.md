---
type: experiment
id: EXP-26
title: "PraNet-V2 with the unweighted consistency (λ 8)"
description: "2026-12-21: \"On the training script's scores, the unweighted consistency at λ 8 beats PraNet-V2 vanilla on every seed (+0.0190 [+0.0097, +0.0283], 6/6) and is level ..."
date: 2026-12-21
status: "complete (training-script scores; official pending)"
hypothesis: "The unweighted consistency, at the λ Polyp-PVT picked, gives PraNet-V2 the gain the weighted FCT did."
preregistered: "yes, 20 Dec (DEC-31; λ fixed by DEC-30 before any run)"
host: "PraNet-V2 (Res2Net-50), Adam 1e-4, batch 8, 29 epochs"
training_split: "1,288 re-annotated images"
experiment_arms: [PRANETV2_S3FUP_L80, PRANETV2_VANILLA, PRANETV2_S3LMUP]
seeds: "1-6"
primary_metric: "five-set mean Dice, paired (training-script scores; official pending)"
checkpoint_selection: "oracle: best five-set epoch (supervisor rule, D15)"
compute_matching: "same as FCT"
implementation_commit: "4e15ca92d"
result_commit: "63dfcdbde"
launcher: "run_1288.sh pranetv2_s3fup"
result_report: research/reports/PRANETV2_UNWEIGHTED_1288.md
report_sha: 5c40cc6bbe5058dad33b27e64c9f0a72cc85e39b
raw_evidence: [evidence/logs/logs_PRANETV2_S3FUP_L80_s*.txt]
verdict: "\"On the training script's scores, the unweighted consistency at λ 8 beats PraNet-V2 vanilla on every seed (+0.0190 [+0.0097, +0.0283], 6/6) and is level with the weighted FCT (+0.0020, 3/6); its masks change 9.8% under a flip, against 15.6% for vanilla. Official scores pending.\""
supersedes: "none"
related_experiments: [EXP-09, EXP-25]
---

# EXP-26 PraNet-V2 with the unweighted consistency (λ 8)

**Verdict (quoted from the report):** "On the training script's scores, the unweighted consistency at λ 8 beats PraNet-V2 vanilla on every seed (+0.0190 [+0.0097, +0.0283], 6/6) and is level with the weighted FCT (+0.0020, 3/6); its masks change 9.8% under a flip, against 15.6% for vanilla. Official scores pending."

- **Hypothesis:** The unweighted consistency, at the λ Polyp-PVT picked, gives PraNet-V2 the gain the weighted FCT did.
- **Pre-registered:** yes, 20 Dec (DEC-31; λ fixed by DEC-30 before any run)
- **Network and recipe:** PraNet-V2 (Res2Net-50), Adam 1e-4, batch 8, 29 epochs
- **Arms:** `PRANETV2_S3FUP_L80`, `PRANETV2_VANILLA`, `PRANETV2_S3LMUP`; seeds 1-6
- **Primary metric:** five-set mean Dice, paired (training-script scores; official pending). **Checkpoint:** oracle: best five-set epoch (supervisor rule, D15)
- **Compute:** same as FCT
- **Report:** [PRANETV2_UNWEIGHTED_1288.md](../../research/reports/PRANETV2_UNWEIGHTED_1288.md)
- **Launcher:** run_1288.sh pranetv2_s3fup
- **Raw evidence:** `evidence/logs/logs_PRANETV2_S3FUP_L80_s*.txt` (per-run rows: [runs.tsv](../artifacts/runs.tsv))
- **Commits:** implementation 4e15ca92d; results 63dfcdbde
- **Related:** [EXP-09](EXP-09.md), [EXP-25](EXP-25.md)

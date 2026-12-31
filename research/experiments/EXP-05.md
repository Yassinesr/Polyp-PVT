---
type: experiment
id: EXP-05
title: "Sweep of the margin factor a, and the graded trust weight S3SIG"
description: "2026-11-10: PolypGen (POLYPGEN_1288.md): \"The margin factor a does not matter either: pooled +0.0087 / +0.0100 / +0.0081 / +0.0086 for a = 0.5 / 1 / 1.5 / 2.\" The ..."
date: 2026-11-10
status: "complete (five-set output only in raw evidence)"
hypothesis: "The lag-or-margin factor a (--fct_lm_a), and the graded trust weight of S3SIG (--fct_weit 6: 1 where the upright is right, 1 + p_o on a missed polyp pixel, 1 - p_o on a false positive), change FCT little."
preregistered: "no"
host: "Polyp-PVT (PVT-v2-b2), AdamW 1e-4, batch 16, 99 epochs"
training_split: "1,288 of the 1,450 images of the usual training split"
experiment_arms: [S3LMUP_A05, S3LMUP_A10, S3LMUP_A15, S3LMUP, S3SIG, PVT_VANILLA]
seeds: "1-6"
primary_metric: "five-set mean Dice, paired; PolypGen pooled"
checkpoint_selection: "oracle: best five-set epoch (supervisor rule, D15)"
compute_matching: "same as FCT"
implementation_commit: "not recorded"
result_commit: "0769a076e"
launcher: "run_seeds.sh, run_1288.sh"
result_report: research/reports/POLYPGEN_1288.md
report_sha: 767f72760f2916469e492af0ecdcdcf74c3123cc
raw_evidence: [evidence/logs/logs_S3LMUP_A*_s*.txt, evidence/logs/logs_S3SIG_s*.txt, evidence/runs/seeds_sweep.out, evidence/runs/seeds_hosts.out, evidence/runs/seeds.out]
verdict: "PolypGen (POLYPGEN_1288.md): \"The margin factor a does not matter either: pooled +0.0087 / +0.0100 / +0.0081 / +0.0086 for a = 0.5 / 1 / 1.5 / 2.\" The five-set tables are in evidence/runs/seeds_sweep.out; no report summarises them."
supersedes: "none"
related_experiments: [EXP-01, EXP-04, EXP-06]
---

# EXP-05 Sweep of the margin factor a, and the graded trust weight S3SIG

**Verdict (quoted from the report):** PolypGen (POLYPGEN_1288.md): "The margin factor a does not matter either: pooled +0.0087 / +0.0100 / +0.0081 / +0.0086 for a = 0.5 / 1 / 1.5 / 2." The five-set tables are in evidence/runs/seeds_sweep.out; no report summarises them.

- **Hypothesis:** The lag-or-margin factor a (--fct_lm_a), and the graded trust weight of S3SIG (--fct_weit 6: 1 where the upright is right, 1 + p_o on a missed polyp pixel, 1 - p_o on a false positive), change FCT little.
- **Pre-registered:** no
- **Network and recipe:** Polyp-PVT (PVT-v2-b2), AdamW 1e-4, batch 16, 99 epochs
- **Arms:** `S3LMUP_A05`, `S3LMUP_A10`, `S3LMUP_A15`, `S3LMUP`, `S3SIG`, `PVT_VANILLA`; seeds 1-6
- **Primary metric:** five-set mean Dice, paired; PolypGen pooled. **Checkpoint:** oracle: best five-set epoch (supervisor rule, D15)
- **Compute:** same as FCT
- **Report:** [POLYPGEN_1288.md](../../research/reports/POLYPGEN_1288.md)
- **Launcher:** run_seeds.sh, run_1288.sh
- **Raw evidence:** `evidence/logs/logs_S3LMUP_A*_s*.txt`, `evidence/logs/logs_S3SIG_s*.txt`, `evidence/runs/seeds_sweep.out`, `evidence/runs/seeds_hosts.out`, `evidence/runs/seeds.out` (per-run rows: [runs.tsv](../artifacts/runs.tsv))
- **Commits:** implementation not recorded; results 0769a076e
- **Related:** [EXP-01](EXP-01.md), [EXP-04](EXP-04.md), [EXP-06](EXP-06.md)

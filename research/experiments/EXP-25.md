---
type: experiment
id: EXP-25
title: "Higher λ: unweighted consistency at 4 and 8, FCT at 4"
description: "2026-12-20: \"The best unweighted λ over 0.5-8 is 8 (0.8713), above FCT's 0.8708 (+0.0005, 4/6), so the paper drops 'the label-aware weight adds Dice'. The unweighted ..."
date: 2026-12-20
status: "complete"
hypothesis: "Unweighted consistency keeps rising with λ past FCT."
preregistered: "yes, 18 Dec (DEC-30, before any run)"
host: "Polyp-PVT (PVT-v2-b2), AdamW 1e-4, batch 16, 99 epochs"
training_split: "1,288 of the 1,450 images of the usual training split"
experiment_arms: [S3FUP_L40, S3FUP_L80, S3LMUP_L40, S3FUP_L20, S3LMUP, S3]
seeds: "1-6"
primary_metric: "five-set mean Dice, paired"
checkpoint_selection: "oracle: best five-set epoch (supervisor rule, D15)"
compute_matching: "same as FCT"
implementation_commit: "e898028dd"
result_commit: "63dfcdbde"
launcher: "run_consistency.sh unweighted_high, fct_high"
result_report: research/reports/CONSISTENCY_FOLLOWUPS_1288.md
report_sha: bad2aa46575817f029fc7940370a5cdd78c4aab5
raw_evidence: [evidence/logs/logs_S3FUP_L40_s*.txt, evidence/logs/logs_S3FUP_L80_s*.txt, evidence/logs/logs_S3LMUP_L40_s*.txt]
verdict: "\"The best unweighted λ over 0.5-8 is 8 (0.8713), above FCT's 0.8708 (+0.0005, 4/6), so the paper drops 'the label-aware weight adds Dice'. The unweighted curve is not monotonic (λ 4: 0.8692), and every consistency arm with λ of 2 or more lies between 0.8692 and 0.8714, within about one seed SD.\""
supersedes: "none"
related_experiments: [EXP-22, EXP-04]
---

# EXP-25 Higher λ: unweighted consistency at 4 and 8, FCT at 4

**Verdict (quoted from the report):** "The best unweighted λ over 0.5-8 is 8 (0.8713), above FCT's 0.8708 (+0.0005, 4/6), so the paper drops 'the label-aware weight adds Dice'. The unweighted curve is not monotonic (λ 4: 0.8692), and every consistency arm with λ of 2 or more lies between 0.8692 and 0.8714, within about one seed SD."

- **Hypothesis:** Unweighted consistency keeps rising with λ past FCT.
- **Pre-registered:** yes, 18 Dec (DEC-30, before any run)
- **Network and recipe:** Polyp-PVT (PVT-v2-b2), AdamW 1e-4, batch 16, 99 epochs
- **Arms:** `S3FUP_L40`, `S3FUP_L80`, `S3LMUP_L40`, `S3FUP_L20`, `S3LMUP`, `S3`; seeds 1-6
- **Primary metric:** five-set mean Dice, paired. **Checkpoint:** oracle: best five-set epoch (supervisor rule, D15)
- **Compute:** same as FCT
- **Report:** [CONSISTENCY_FOLLOWUPS_1288.md](../../research/reports/CONSISTENCY_FOLLOWUPS_1288.md)
- **Launcher:** run_consistency.sh unweighted_high, fct_high
- **Raw evidence:** `evidence/logs/logs_S3FUP_L40_s*.txt`, `evidence/logs/logs_S3FUP_L80_s*.txt`, `evidence/logs/logs_S3LMUP_L40_s*.txt` (per-run rows: [runs.tsv](../artifacts/runs.tsv))
- **Commits:** implementation e898028dd; results 63dfcdbde
- **Related:** [EXP-22](EXP-22.md), [EXP-04](EXP-04.md)

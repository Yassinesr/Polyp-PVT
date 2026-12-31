---
type: experiment
id: EXP-35
title: "Do plain flips remove the systematic flip bias as well as FCT?"
description: "2026-12-26: \"Plain flip augmentation removes about three quarters of the systematic flip bias on both networks (75% on Polyp-PVT, 77% on PraNet-V2), and FCT is not ..."
date: 2026-12-26
status: "complete"
hypothesis: "FCT removes clearly more of the systematic flip bias than plain flip augmentation."
preregistered: "yes, 26 Dec (DEC-38, 432936100, before any plain-flips row); instability follow-up post hoc"
host: "Polyp-PVT, PraNet-V2 (inference only)"
training_split: "1,288 of the 1,450 images of the usual training split"
experiment_arms: [PVT_VANILLA, PVT_FLIP1, S3, S3FUP_L80, PRANETV2_VANILLA, PRANETV2_FLIP1, PRANETV2_S3, PRANETV2_S3FUP_L80]
seeds: "1-6"
primary_metric: "systematic mask change (repeats across seeds), mean of both flips"
checkpoint_selection: "oracle: best five-set epoch (supervisor rule, D15)"
compute_matching: "n/a (inference)"
implementation_commit: "432936100"
result_commit: "904f645c1"
launcher: "cause_probe.py"
result_report: research/reports/FLIPS_VS_FCT_BIAS_1288.md
report_sha: 8943b351b786f67fd801f3fc60ac6a929f60dead
raw_evidence: [evidence/tables/cause_flips.tsv, evidence/tables/cause_pairs_flips.tsv, evidence/runs/flips_analysis.txt, evidence/runs/flips_followup.txt]
verdict: "\"Plain flip augmentation removes about three quarters of the systematic flip bias on both networks (75% on Polyp-PVT, 77% on PraNet-V2), and FCT is not shown to remove more (77% and 79%; FCT / plain flips 0.93 [0.77, 1.11] and 0.92 [0.67, 1.26]): by the rule, not settled. FCT's index is lower on every seed of both networks because it also removes more of the instability that differs from seed to seed.\""
supersedes: "none"
related_experiments: [EXP-32, EXP-14, EXP-17]
---

# EXP-35 Do plain flips remove the systematic flip bias as well as FCT?

**Verdict (quoted from the report):** "Plain flip augmentation removes about three quarters of the systematic flip bias on both networks (75% on Polyp-PVT, 77% on PraNet-V2), and FCT is not shown to remove more (77% and 79%; FCT / plain flips 0.93 [0.77, 1.11] and 0.92 [0.67, 1.26]): by the rule, not settled. FCT's index is lower on every seed of both networks because it also removes more of the instability that differs from seed to seed."

- **Hypothesis:** FCT removes clearly more of the systematic flip bias than plain flip augmentation.
- **Pre-registered:** yes, 26 Dec (DEC-38, 432936100, before any plain-flips row); instability follow-up post hoc
- **Network and recipe:** Polyp-PVT, PraNet-V2 (inference only)
- **Arms:** `PVT_VANILLA`, `PVT_FLIP1`, `S3`, `S3FUP_L80`, `PRANETV2_VANILLA`, `PRANETV2_FLIP1`, `PRANETV2_S3`, `PRANETV2_S3FUP_L80`; seeds 1-6
- **Primary metric:** systematic mask change (repeats across seeds), mean of both flips. **Checkpoint:** oracle: best five-set epoch (supervisor rule, D15)
- **Compute:** n/a (inference)
- **Report:** [FLIPS_VS_FCT_BIAS_1288.md](../../research/reports/FLIPS_VS_FCT_BIAS_1288.md)
- **Launcher:** cause_probe.py
- **Raw evidence:** `evidence/tables/cause_flips.tsv`, `evidence/tables/cause_pairs_flips.tsv`, `evidence/runs/flips_analysis.txt`, `evidence/runs/flips_followup.txt` (per-run rows: [runs.tsv](../artifacts/runs.tsv))
- **Commits:** implementation 432936100; results 904f645c1
- **Related:** [EXP-32](EXP-32.md), [EXP-14](EXP-14.md), [EXP-17](EXP-17.md)

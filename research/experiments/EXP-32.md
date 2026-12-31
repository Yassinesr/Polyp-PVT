---
type: experiment
id: EXP-32
title: "What drives the flip bias: causal tests and mirror training"
description: "2026-12-23: \"The polyp training data set the direction of the upside-down bias: retraining Polyp-PVT on an upside-down copy of the data reverses it (r = -0.72 [-0.79, ..."
date: 2026-12-23
status: "complete"
hypothesis: "The flip bias is a systematic preference made in the encoder, and its direction is set by the polyp training data."
preregistered: "yes, 22 Dec (DEC-35, c448c1571, before any row); follow-up post hoc"
host: "Polyp-PVT, PraNet-V2, ASGNet (inference); Polyp-PVT (mirror training)"
training_split: "1,288 of the 1,450 images of the usual training split"
experiment_arms: [PVT_VANILLA, PRANETV2_VANILLA, ASGNET_VANILLA, S3FUP_L80, PVT_VANILLA_MIRROR]
seeds: "1-6 (mirror 1-3)"
primary_metric: "correlation of the systematic mask change, vanilla against mirror-trained, upside-down flip"
checkpoint_selection: "oracle: best five-set epoch (supervisor rule, D15) (mirror: on the mirrored test sets)"
compute_matching: "as vanilla"
implementation_commit: "c448c1571"
result_commit: "d7ebac9e1"
launcher: "run_1288.sh vanilla_mirror; cause_probe.py"
result_report: research/reports/BIAS_CAUSE_1288.md
report_sha: 3c93ced982d1d84930864598a4002883bd4a9bfe
raw_evidence: [evidence/tables/cause.tsv, evidence/tables/cause_pairs.tsv, evidence/runs/cause_analysis.txt, evidence/runs/cause_followup.txt, evidence/logs/logs_PVT_VANILLA_MIRROR_s*.txt]
verdict: "\"The polyp training data set the direction of the upside-down bias: retraining Polyp-PVT on an upside-down copy of the data reverses it (r = -0.72 [-0.79, -0.65]; vanilla is 3.4 Dice points better upright, the mirror-trained network 2.3 points better upside-down). The sampling grid is not the main cause, and the encoder alone is enough to produce the change. But only 4-22% of the mask change repeats from seed to seed: most of it is instability on hard images that differs with every retraining, so the index measures orientation sensitivity, of which the systematic bias is a part.\""
supersedes: "none"
related_experiments: [EXP-30, EXP-28, EXP-20]
---

# EXP-32 What drives the flip bias: causal tests and mirror training

**Verdict (quoted from the report):** "The polyp training data set the direction of the upside-down bias: retraining Polyp-PVT on an upside-down copy of the data reverses it (r = -0.72 [-0.79, -0.65]; vanilla is 3.4 Dice points better upright, the mirror-trained network 2.3 points better upside-down). The sampling grid is not the main cause, and the encoder alone is enough to produce the change. But only 4-22% of the mask change repeats from seed to seed: most of it is instability on hard images that differs with every retraining, so the index measures orientation sensitivity, of which the systematic bias is a part."

- **Hypothesis:** The flip bias is a systematic preference made in the encoder, and its direction is set by the polyp training data.
- **Pre-registered:** yes, 22 Dec (DEC-35, c448c1571, before any row); follow-up post hoc
- **Network and recipe:** Polyp-PVT, PraNet-V2, ASGNet (inference); Polyp-PVT (mirror training)
- **Arms:** `PVT_VANILLA`, `PRANETV2_VANILLA`, `ASGNET_VANILLA`, `S3FUP_L80`, `PVT_VANILLA_MIRROR`; seeds 1-6 (mirror 1-3)
- **Primary metric:** correlation of the systematic mask change, vanilla against mirror-trained, upside-down flip. **Checkpoint:** oracle: best five-set epoch (supervisor rule, D15) (mirror: on the mirrored test sets)
- **Compute:** as vanilla
- **Report:** [BIAS_CAUSE_1288.md](../../research/reports/BIAS_CAUSE_1288.md)
- **Launcher:** run_1288.sh vanilla_mirror; cause_probe.py
- **Raw evidence:** `evidence/tables/cause.tsv`, `evidence/tables/cause_pairs.tsv`, `evidence/runs/cause_analysis.txt`, `evidence/runs/cause_followup.txt`, `evidence/logs/logs_PVT_VANILLA_MIRROR_s*.txt` (per-run rows: [runs.tsv](../artifacts/runs.tsv))
- **Commits:** implementation c448c1571; results d7ebac9e1
- **Related:** [EXP-30](EXP-30.md), [EXP-28](EXP-28.md), [EXP-20](EXP-20.md)

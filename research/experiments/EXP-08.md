---
type: experiment
id: EXP-08
title: "ASGNet: vanilla vs FCT"
description: "2026-11-07: Report table: five-set \"mean 0.8584+-0.0042 0.8615+-0.0033 +0.0031 [ +0.0000, +0.0061] 0.049 0.203 5/6 yes\"; ETIS \"+0.0169 [ +0.0008, +0.0330]\". ASGNet ..."
date: 2026-11-07
status: "complete; host dropped afterwards"
hypothesis: "FCT transfers to a third network (ASGNet, PVTv2-b3)."
preregistered: "no"
host: "ASGNet (PVTv2-b3), Adam 1e-4, batch 40 (8x5 accum), 80 epochs, fp32"
training_split: "1,288 of the 1,450 images of the usual training split"
experiment_arms: [ASGNET_VANILLA, ASGNET_S3LMUP]
seeds: "1-6"
primary_metric: "five-set mean Dice, paired"
checkpoint_selection: "oracle: best five-set epoch (supervisor rule, D15)"
compute_matching: "same recipe both arms"
implementation_commit: "not recorded"
result_commit: "not recorded"
launcher: "run_1288.sh, run_seeds.sh"
result_report: research/reports/ASGNET_1288.md
report_sha: ad82a8afcbb044f4224bf9845e7b06ab080d5950
raw_evidence: [evidence/logs/logs_ASGNET_*_s*.txt, evidence/runs/seeds_hosts.out]
verdict: "Report table: five-set \"mean 0.8584+-0.0042 0.8615+-0.0033 +0.0031 [ +0.0000, +0.0061] 0.049 0.203 5/6 yes\"; ETIS \"+0.0169 [ +0.0008, +0.0330]\". ASGNet already flips in its own recipe."
supersedes: "none"
related_experiments: [EXP-01]
---

# EXP-08 ASGNet: vanilla vs FCT

**Verdict (quoted from the report):** Report table: five-set "mean 0.8584+-0.0042 0.8615+-0.0033 +0.0031 [ +0.0000, +0.0061] 0.049 0.203 5/6 yes"; ETIS "+0.0169 [ +0.0008, +0.0330]". ASGNet already flips in its own recipe.

- **Hypothesis:** FCT transfers to a third network (ASGNet, PVTv2-b3).
- **Pre-registered:** no
- **Network and recipe:** ASGNet (PVTv2-b3), Adam 1e-4, batch 40 (8x5 accum), 80 epochs, fp32
- **Arms:** `ASGNET_VANILLA`, `ASGNET_S3LMUP`; seeds 1-6
- **Primary metric:** five-set mean Dice, paired. **Checkpoint:** oracle: best five-set epoch (supervisor rule, D15)
- **Compute:** same recipe both arms
- **Report:** [ASGNET_1288.md](../../research/reports/ASGNET_1288.md)
- **Launcher:** run_1288.sh, run_seeds.sh
- **Raw evidence:** `evidence/logs/logs_ASGNET_*_s*.txt`, `evidence/runs/seeds_hosts.out` (per-run rows: [runs.tsv](../artifacts/runs.tsv))
- **Commits:** implementation not recorded; results not recorded
- **Related:** [EXP-01](EXP-01.md)

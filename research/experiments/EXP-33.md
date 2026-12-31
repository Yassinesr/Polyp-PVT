---
type: experiment
id: EXP-33
title: "Which cue carries the flip bias: polyp or surroundings, and the polyp's shading"
description: "2026-12-24: \"The polyp itself carries the upside-down bias: flipping only the polyp in place accounts for 84% (ASGNet), 74% (PraNet-V2) and 75% (Polyp-PVT) of the ..."
date: 2026-12-24
status: "complete"
hypothesis: "Networks learn the usual direction of light on a polyp, and a flip reverses it."
preregistered: "yes, 23 Dec (DEC-36, f35585b04, before any row)"
host: "Polyp-PVT, PraNet-V2, ASGNet (inference); Polyp-PVT (opposite-light training)"
training_split: "1,288 of the 1,450 images of the usual training split"
experiment_arms: [PVT_VANILLA, PRANETV2_VANILLA, ASGNET_VANILLA, S3FUP_L80, PVT_VANILLA_MIRROR, PVT_VANILLA_LITLOW, PVT_VANILLA_LITHIGH]
seeds: "1-6 (mirror, opposite light: 1-3)"
primary_metric: "share of the preference for upright (Dice) made by the polyp and by its linear shading"
checkpoint_selection: "oracle: best five-set epoch (supervisor rule, D15)"
compute_matching: "as vanilla"
implementation_commit: "f35585b04"
result_commit: "c1b29b89c"
launcher: "cue_probe.py; run_1288.sh vanilla_litlow, vanilla_lithigh"
result_report: research/reports/BIAS_CUE_1288.md
report_sha: 41aba374c2d04e272b2ab9131bf79d7f0477ef42
raw_evidence: [evidence/tables/cue.tsv, evidence/runs/cue_analysis.txt, evidence/runs/polyp_shading.txt, evidence/logs/logs_PVT_VANILLA_LITLOW_s*.txt, evidence/logs/logs_PVT_VANILLA_LITHIGH_s*.txt]
verdict: "\"The polyp itself carries the upside-down bias: flipping only the polyp in place accounts for 84% (ASGNet), 74% (PraNet-V2) and 75% (Polyp-PVT) of the preference for upright, and the surroundings for the rest. The direction of light on the polyp is not the cause: reversing its linear brightness ramp accounts for 6-13%, and the registered effect is not above 0 on Polyp-PVT or ASGNet. Training on polyps lit from opposite sides did not change the preference on real images (-0.14 [-3.06, +2.84] points). Which property of the polyp's appearance the networks use is unknown.\""
supersedes: "none"
related_experiments: [EXP-32, EXP-30]
---

# EXP-33 Which cue carries the flip bias: polyp or surroundings, and the polyp's shading

**Verdict (quoted from the report):** "The polyp itself carries the upside-down bias: flipping only the polyp in place accounts for 84% (ASGNet), 74% (PraNet-V2) and 75% (Polyp-PVT) of the preference for upright, and the surroundings for the rest. The direction of light on the polyp is not the cause: reversing its linear brightness ramp accounts for 6-13%, and the registered effect is not above 0 on Polyp-PVT or ASGNet. Training on polyps lit from opposite sides did not change the preference on real images (-0.14 [-3.06, +2.84] points). Which property of the polyp's appearance the networks use is unknown."

- **Hypothesis:** Networks learn the usual direction of light on a polyp, and a flip reverses it.
- **Pre-registered:** yes, 23 Dec (DEC-36, f35585b04, before any row)
- **Network and recipe:** Polyp-PVT, PraNet-V2, ASGNet (inference); Polyp-PVT (opposite-light training)
- **Arms:** `PVT_VANILLA`, `PRANETV2_VANILLA`, `ASGNET_VANILLA`, `S3FUP_L80`, `PVT_VANILLA_MIRROR`, `PVT_VANILLA_LITLOW`, `PVT_VANILLA_LITHIGH`; seeds 1-6 (mirror, opposite light: 1-3)
- **Primary metric:** share of the preference for upright (Dice) made by the polyp and by its linear shading. **Checkpoint:** oracle: best five-set epoch (supervisor rule, D15)
- **Compute:** as vanilla
- **Report:** [BIAS_CUE_1288.md](../../research/reports/BIAS_CUE_1288.md)
- **Launcher:** cue_probe.py; run_1288.sh vanilla_litlow, vanilla_lithigh
- **Raw evidence:** `evidence/tables/cue.tsv`, `evidence/runs/cue_analysis.txt`, `evidence/runs/polyp_shading.txt`, `evidence/logs/logs_PVT_VANILLA_LITLOW_s*.txt`, `evidence/logs/logs_PVT_VANILLA_LITHIGH_s*.txt` (per-run rows: [runs.tsv](../artifacts/runs.tsv))
- **Commits:** implementation f35585b04; results c1b29b89c
- **Related:** [EXP-32](EXP-32.md), [EXP-30](EXP-30.md)

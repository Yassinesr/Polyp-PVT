---
type: experiment
id: EXP-36
title: "Does the bias follow the share of upside-down training images?"
description: "2026-12-28: \"Dose response on both networks: from 25% to 75% upside-down training images the preference for upright falls by 2.44 Dice points on Polyp-PVT (95% over ..."
date: 2026-12-28
status: "complete"
hypothesis: "The preference for upright falls as the share of upside-down training images rises."
preregistered: "yes, 26 Dec (DEC-39, b86e026c1, before any mixed run)"
host: "Polyp-PVT, PraNet-V2"
training_split: "1,288 of the 1,450 images of the usual training split"
experiment_arms: [PVT_VANILLA, PVT_VANILLA_MIX25, PVT_VANILLA_MIX50, PVT_VANILLA_MIX75, PVT_VANILLA_MIRROR, PRANETV2_VANILLA, PRANETV2_VANILLA_MIX25, PRANETV2_VANILLA_MIX50, PRANETV2_VANILLA_MIX75, PRANETV2_VANILLA_MIRROR]
seeds: "1-3 (Polyp-PVT mixes, both mirror arms); 1-6 (the rest)"
primary_metric: "Dice upright minus Dice upside-down, change from 25% to 75%"
checkpoint_selection: "oracle: best five-set epoch (supervisor rule, D15) (mixes: on test sets mixed in the same share); last epoch as a check"
compute_matching: "1x"
implementation_commit: "b86e026c1"
result_commit: "410e1d695"
launcher: "run_mix.sh"
result_report: research/reports/DOSE_RESPONSE_1288.md
report_sha: 43781225c2d05555c16f79a642cabafa800f3e48
raw_evidence: [evidence/tables/mix.tsv, evidence/runs/mix_analysis.txt, evidence/logs/logs_PVT_VANILLA_MIX*_s*.txt, evidence/logs/logs_PRANETV2_VANILLA_MIX*_s*.txt]
verdict: "\"Dose response on both networks: from 25% to 75% upside-down training images the preference for upright falls by 2.44 Dice points on Polyp-PVT (95% over images 1.57 to 3.34, over runs 0.37 to 4.50) and by 2.31 on PraNet-V2 (1.43 to 3.25, 0.91 to 3.70), in order, between the two ends, at the best and at the last epoch. With half of the images turned, no preference is shown on either network.\""
supersedes: "none"
related_experiments: [EXP-32, EXP-34]
---

# EXP-36 Does the bias follow the share of upside-down training images?

**Verdict (quoted from the report):** "Dose response on both networks: from 25% to 75% upside-down training images the preference for upright falls by 2.44 Dice points on Polyp-PVT (95% over images 1.57 to 3.34, over runs 0.37 to 4.50) and by 2.31 on PraNet-V2 (1.43 to 3.25, 0.91 to 3.70), in order, between the two ends, at the best and at the last epoch. With half of the images turned, no preference is shown on either network."

- **Hypothesis:** The preference for upright falls as the share of upside-down training images rises.
- **Pre-registered:** yes, 26 Dec (DEC-39, b86e026c1, before any mixed run)
- **Network and recipe:** Polyp-PVT, PraNet-V2
- **Arms:** `PVT_VANILLA`, `PVT_VANILLA_MIX25`, `PVT_VANILLA_MIX50`, `PVT_VANILLA_MIX75`, `PVT_VANILLA_MIRROR`, `PRANETV2_VANILLA`, `PRANETV2_VANILLA_MIX25`, `PRANETV2_VANILLA_MIX50`, `PRANETV2_VANILLA_MIX75`, `PRANETV2_VANILLA_MIRROR`; seeds 1-3 (Polyp-PVT mixes, both mirror arms); 1-6 (the rest)
- **Primary metric:** Dice upright minus Dice upside-down, change from 25% to 75%. **Checkpoint:** oracle: best five-set epoch (supervisor rule, D15) (mixes: on test sets mixed in the same share); last epoch as a check
- **Compute:** 1x
- **Report:** [DOSE_RESPONSE_1288.md](../../research/reports/DOSE_RESPONSE_1288.md)
- **Launcher:** run_mix.sh
- **Raw evidence:** `evidence/tables/mix.tsv`, `evidence/runs/mix_analysis.txt`, `evidence/logs/logs_PVT_VANILLA_MIX*_s*.txt`, `evidence/logs/logs_PRANETV2_VANILLA_MIX*_s*.txt` (per-run rows: [runs.tsv](../artifacts/runs.tsv))
- **Commits:** implementation b86e026c1; results 410e1d695
- **Related:** [EXP-32](EXP-32.md), [EXP-34](EXP-34.md)

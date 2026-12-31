---
type: experiment
id: EXP-34
title: "Second mirror experiment (PraNet-V2), and which property of the polyp carries the bias"
description: "2026-12-25: \"The polyp training data set the direction of the upside-down bias in PraNet-V2 too: mirror training reverses it (r = -0.61 [-0.77, -0.46]; preference +3.3 ..."
date: 2026-12-25
status: "complete"
hypothesis: "The polyp data set the direction in PraNet-V2 too; one property of the polyp (light, detail, rim or outline) carries most of the bias."
preregistered: "yes, 24 Dec (DEC-37, f93100352, before any row)"
host: "Polyp-PVT, PraNet-V2, ASGNet (inference); PraNet-V2 (mirror training)"
training_split: "1,288 of the 1,450 images of the usual training split"
experiment_arms: [PVT_VANILLA, PRANETV2_VANILLA, ASGNET_VANILLA, S3FUP_L80, PVT_VANILLA_MIRROR, PRANETV2_VANILLA_MIRROR]
seeds: "1-6 (mirror 1-3)"
primary_metric: "correlation of the systematic change, vanilla against mirror-trained; part of the preference per property, against a left-right control edit"
checkpoint_selection: "oracle: best five-set epoch (supervisor rule, D15) (mirror: on the mirrored test sets)"
compute_matching: "as vanilla"
implementation_commit: "f93100352"
result_commit: "d4fdeb9d8"
launcher: "run_1288.sh pranetv2_mirror; part_probe.py; cause_probe.py"
result_report: research/reports/BIAS_PARTS_1288.md
report_sha: 524c2595c83c1124b719705272e5cae334c5d20c
raw_evidence: [evidence/tables/part.tsv, evidence/tables/cause_pn2.tsv, evidence/tables/cause_pairs_pn2.tsv, evidence/runs/part_analysis.txt, evidence/runs/cause_analysis_pn2.txt, evidence/logs/logs_PRANETV2_VANILLA_MIRROR_s*.txt]
verdict: "\"The polyp training data set the direction of the upside-down bias in PraNet-V2 too: mirror training reverses it (r = -0.61 [-0.77, -0.46]; preference +3.3 points upright before, -2.0 after). No single property of the polyp carries the bias across networks: light and colour, fine detail and rim each fail the contributor rule. Which property matters most differs by network: in the two PVTv2 networks 63-74% of the polyp's part is left after all three are turned, which points to the outline and how the parts fit together; in the Res2Net network light and colour make about half and the outline nothing measurable.\""
supersedes: "none"
related_experiments: [EXP-33, EXP-32]
---

# EXP-34 Second mirror experiment (PraNet-V2), and which property of the polyp carries the bias

**Verdict (quoted from the report):** "The polyp training data set the direction of the upside-down bias in PraNet-V2 too: mirror training reverses it (r = -0.61 [-0.77, -0.46]; preference +3.3 points upright before, -2.0 after). No single property of the polyp carries the bias across networks: light and colour, fine detail and rim each fail the contributor rule. Which property matters most differs by network: in the two PVTv2 networks 63-74% of the polyp's part is left after all three are turned, which points to the outline and how the parts fit together; in the Res2Net network light and colour make about half and the outline nothing measurable."

- **Hypothesis:** The polyp data set the direction in PraNet-V2 too; one property of the polyp (light, detail, rim or outline) carries most of the bias.
- **Pre-registered:** yes, 24 Dec (DEC-37, f93100352, before any row)
- **Network and recipe:** Polyp-PVT, PraNet-V2, ASGNet (inference); PraNet-V2 (mirror training)
- **Arms:** `PVT_VANILLA`, `PRANETV2_VANILLA`, `ASGNET_VANILLA`, `S3FUP_L80`, `PVT_VANILLA_MIRROR`, `PRANETV2_VANILLA_MIRROR`; seeds 1-6 (mirror 1-3)
- **Primary metric:** correlation of the systematic change, vanilla against mirror-trained; part of the preference per property, against a left-right control edit. **Checkpoint:** oracle: best five-set epoch (supervisor rule, D15) (mirror: on the mirrored test sets)
- **Compute:** as vanilla
- **Report:** [BIAS_PARTS_1288.md](../../research/reports/BIAS_PARTS_1288.md)
- **Launcher:** run_1288.sh pranetv2_mirror; part_probe.py; cause_probe.py
- **Raw evidence:** `evidence/tables/part.tsv`, `evidence/tables/cause_pn2.tsv`, `evidence/tables/cause_pairs_pn2.tsv`, `evidence/runs/part_analysis.txt`, `evidence/runs/cause_analysis_pn2.txt`, `evidence/logs/logs_PRANETV2_VANILLA_MIRROR_s*.txt` (per-run rows: [runs.tsv](../artifacts/runs.tsv))
- **Commits:** implementation f93100352; results d4fdeb9d8
- **Related:** [EXP-33](EXP-33.md), [EXP-32](EXP-32.md)

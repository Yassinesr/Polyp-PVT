---
type: experiment
id: EXP-24
title: "Orientation-bias audit across six networks"
description: "2026-12-20: \"Every network is orientation-biased: flipping a test image changes the mask by 8.1% to 15.6% on average, across five families (CNN, transformer, Mamba, ..."
date: 2026-12-20
status: "complete"
hypothesis: "Orientation bias is not specific to the PraNet family: every polyp network trained on the same split changes its mask under a flip."
preregistered: "no (existing checkpoints, measured right after each run trained)"
host: "six networks, each with its paper's loss and recipe, on the 1,288 split: PraNet-V2, Polyp-PVT, PVT-CASCADE, HGM, ASGNet, SAM2-UNet"
training_split: "1,288 of the 1,450 images of the usual training split"
experiment_arms: [PRANETV2_VANILLA, PVT_VANILLA, CASCADE_VANILLA, HGM_VANILLA, ASGNET_VANILLA, SAM2UNET_VANILLA]
seeds: "1-6 (HGM 1-3)"
primary_metric: "mask change under a flip (flip_gap.py), test-set mean"
checkpoint_selection: "oracle: best five-set epoch (supervisor rule, D15)"
compute_matching: "n/a (inference)"
implementation_commit: "flip_gap.py"
result_commit: "0769a076e, earlier rows"
launcher: "run_1288.sh infer_arm (flip_gap.py after each run)"
result_report: research/reports/ORIENTATION_AUDIT_1288.md
report_sha: 0b1deb89d3485974a869174636a3174334a4f1c6
raw_evidence: [evidence/tables/flip_gap.tsv]
verdict: "\"Every network is orientation-biased: flipping a test image changes the mask by 8.1% to 15.6% on average, across five families (CNN, transformer, Mamba, frequency, foundation model). The bias is largest at the unseen hospitals (ColonDB 12-20%, ETIS 13-26%) and smallest on the training images (2-9%). The four networks whose recipes do not flip (or were not checked) sit at 11.0-15.6%; the two whose recipes flip sit at 8.1-9.1%.\""
supersedes: "none"
related_experiments: [EXP-10, EXP-20]
---

# EXP-24 Orientation-bias audit across six networks

**Verdict (quoted from the report):** "Every network is orientation-biased: flipping a test image changes the mask by 8.1% to 15.6% on average, across five families (CNN, transformer, Mamba, frequency, foundation model). The bias is largest at the unseen hospitals (ColonDB 12-20%, ETIS 13-26%) and smallest on the training images (2-9%). The four networks whose recipes do not flip (or were not checked) sit at 11.0-15.6%; the two whose recipes flip sit at 8.1-9.1%."

- **Hypothesis:** Orientation bias is not specific to the PraNet family: every polyp network trained on the same split changes its mask under a flip.
- **Pre-registered:** no (existing checkpoints, measured right after each run trained)
- **Network and recipe:** six networks, each with its paper's loss and recipe, on the 1,288 split: PraNet-V2, Polyp-PVT, PVT-CASCADE, HGM, ASGNet, SAM2-UNet
- **Arms:** `PRANETV2_VANILLA`, `PVT_VANILLA`, `CASCADE_VANILLA`, `HGM_VANILLA`, `ASGNET_VANILLA`, `SAM2UNET_VANILLA`; seeds 1-6 (HGM 1-3)
- **Primary metric:** mask change under a flip (flip_gap.py), test-set mean. **Checkpoint:** oracle: best five-set epoch (supervisor rule, D15)
- **Compute:** n/a (inference)
- **Report:** [ORIENTATION_AUDIT_1288.md](../../research/reports/ORIENTATION_AUDIT_1288.md)
- **Launcher:** run_1288.sh infer_arm (flip_gap.py after each run)
- **Raw evidence:** `evidence/tables/flip_gap.tsv` (per-run rows: [runs.tsv](../artifacts/runs.tsv))
- **Commits:** implementation flip_gap.py; results 0769a076e, earlier rows
- **Related:** [EXP-10](EXP-10.md), [EXP-20](EXP-20.md)

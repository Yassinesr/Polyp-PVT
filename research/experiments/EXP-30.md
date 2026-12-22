---
type: experiment
id: EXP-30
title: "Why networks change under a flip, and whether the index flags failures"
description: "2026-12-22: \"Networks change under a flip because nothing in their design or training ties the orientations together, and the change surfaces on hard images: the same ..."
date: 2026-12-22
status: "complete"
hypothesis: "The flip bias is orientation-specific and shared across networks because the same images trigger it, and the per-image index flags failures without a label."
preregistered: "yes, 22 Dec (DEC-33, before any row); checks A-C post hoc"
host: "Polyp-PVT, PraNet-V2, ASGNet, vanilla and (first two) unweighted FCT checkpoints (inference only)"
training_split: "1,288 re-annotated images"
experiment_arms: [PVT_VANILLA, PRANETV2_VANILLA, ASGNET_VANILLA, S3FUP_L80, PRANETV2_S3FUP_L80]
seeds: "1-3"
primary_metric: "per-image mask change (flips, quarter turn, 4-px shift) and Dice; AUROC for Dice < 0.5"
checkpoint_selection: "oracle: best five-set epoch (supervisor rule, D15)"
compute_matching: "n/a (inference)"
implementation_commit: "b8ea74abc"
result_commit: "24edec648"
launcher: "bias_probe.py"
result_report: research/reports/BIAS_MECHANISM_1288.md
report_sha: 3e21d63768bbfb8dc3cbd66e01d7e94b97facc50
raw_evidence: [evidence/tables/bias_probe.tsv, evidence/tables/bias_probe_fct.tsv, evidence/runs/bias_analysis.txt]
verdict: "\"Networks change under a flip because nothing in their design or training ties the orientations together, and the change surfaces on hard images: the same images are unstable in a CNN and in transformers, the change is usually a confident decision about a region rather than an edge wobble, and polyp size, position, contrast and the dark border explain at most 13% of it. As registered, the index fails the reliability rule (PraNet-V2 AUROC 0.736, below 0.75), because it cannot see an image on which the network finds nothing in every orientation.\""
supersedes: "none"
related_experiments: [EXP-28, EXP-29, EXP-20]
---

# EXP-30 Why networks change under a flip, and whether the index flags failures

**Verdict (quoted from the report):** "Networks change under a flip because nothing in their design or training ties the orientations together, and the change surfaces on hard images: the same images are unstable in a CNN and in transformers, the change is usually a confident decision about a region rather than an edge wobble, and polyp size, position, contrast and the dark border explain at most 13% of it. As registered, the index fails the reliability rule (PraNet-V2 AUROC 0.736, below 0.75), because it cannot see an image on which the network finds nothing in every orientation."

- **Hypothesis:** The flip bias is orientation-specific and shared across networks because the same images trigger it, and the per-image index flags failures without a label.
- **Pre-registered:** yes, 22 Dec (DEC-33, before any row); checks A-C post hoc
- **Network and recipe:** Polyp-PVT, PraNet-V2, ASGNet, vanilla and (first two) unweighted FCT checkpoints (inference only)
- **Arms:** `PVT_VANILLA`, `PRANETV2_VANILLA`, `ASGNET_VANILLA`, `S3FUP_L80`, `PRANETV2_S3FUP_L80`; seeds 1-3
- **Primary metric:** per-image mask change (flips, quarter turn, 4-px shift) and Dice; AUROC for Dice < 0.5. **Checkpoint:** oracle: best five-set epoch (supervisor rule, D15)
- **Compute:** n/a (inference)
- **Report:** [BIAS_MECHANISM_1288.md](../../research/reports/BIAS_MECHANISM_1288.md)
- **Launcher:** bias_probe.py
- **Raw evidence:** `evidence/tables/bias_probe.tsv`, `evidence/tables/bias_probe_fct.tsv`, `evidence/runs/bias_analysis.txt` (per-run rows: [runs.tsv](../artifacts/runs.tsv))
- **Commits:** implementation b8ea74abc; results 24edec648
- **Related:** [EXP-28](EXP-28.md), [EXP-29](EXP-29.md), [EXP-20](EXP-20.md)

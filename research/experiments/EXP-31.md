---
type: experiment
id: EXP-31
title: "The corrected orientation index on PolypGen"
description: "2026-12-22: \"The corrected orientation index passes: on PolypGen it flags failed masks (Dice below 0.5) with AUROC 0.906 (Polyp-PVT), 0.943 (PraNet-V2) and 0.875 ..."
date: 2026-12-22
status: "complete"
hypothesis: "The orientation index, with an empty mask counted as fully unstable, flags failed masks without a label on images and checkpoints not used to find the correction."
preregistered: "yes, 22 Dec (DEC-34, 251def997, before any row); per-centre check post hoc; PolypGen scored with your go-ahead"
host: "Polyp-PVT, PraNet-V2, ASGNet, vanilla and (first two) unweighted FCT checkpoints (inference only)"
training_split: "1,288 of the 1,450 images of the usual training split"
experiment_arms: [PVT_VANILLA, PRANETV2_VANILLA, ASGNET_VANILLA, S3FUP_L80, PRANETV2_S3FUP_L80]
seeds: "4-6"
primary_metric: "AUROC of the corrected index for Dice < 0.5, PolypGen pooled"
checkpoint_selection: "oracle: best five-set epoch (supervisor rule, D15) (PolypGen never used to pick)"
compute_matching: "n/a (inference)"
implementation_commit: "251def997"
result_commit: "0721e16fc"
launcher: "bias_probe.py"
result_report: research/reports/INDEX_POLYPGEN_1288.md
report_sha: 0fb4fde7d8f9e650162d9fcebbee08621405fca5
raw_evidence: [evidence/tables/bias_probe_polypgen.tsv, evidence/tables/bias_probe_polypgen_fct.tsv, evidence/runs/index_test_polypgen.txt, evidence/runs/index_test_checks.txt]
verdict: "\"The corrected orientation index passes: on PolypGen it flags failed masks (Dice below 0.5) with AUROC 0.906 (Polyp-PVT), 0.943 (PraNet-V2) and 0.875 (ASGNet), against the preset 0.75. It warns better than a 4-pixel shift on all three networks, but not better than the network's own confidence: the difference on Polyp-PVT (+0.006 [-0.007, +0.020]) does not exclude 0.\""
supersedes: "none"
related_experiments: [EXP-30, EXP-27]
---

# EXP-31 The corrected orientation index on PolypGen

**Verdict (quoted from the report):** "The corrected orientation index passes: on PolypGen it flags failed masks (Dice below 0.5) with AUROC 0.906 (Polyp-PVT), 0.943 (PraNet-V2) and 0.875 (ASGNet), against the preset 0.75. It warns better than a 4-pixel shift on all three networks, but not better than the network's own confidence: the difference on Polyp-PVT (+0.006 [-0.007, +0.020]) does not exclude 0."

- **Hypothesis:** The orientation index, with an empty mask counted as fully unstable, flags failed masks without a label on images and checkpoints not used to find the correction.
- **Pre-registered:** yes, 22 Dec (DEC-34, 251def997, before any row); per-centre check post hoc; PolypGen scored with your go-ahead
- **Network and recipe:** Polyp-PVT, PraNet-V2, ASGNet, vanilla and (first two) unweighted FCT checkpoints (inference only)
- **Arms:** `PVT_VANILLA`, `PRANETV2_VANILLA`, `ASGNET_VANILLA`, `S3FUP_L80`, `PRANETV2_S3FUP_L80`; seeds 4-6
- **Primary metric:** AUROC of the corrected index for Dice < 0.5, PolypGen pooled. **Checkpoint:** oracle: best five-set epoch (supervisor rule, D15) (PolypGen never used to pick)
- **Compute:** n/a (inference)
- **Report:** [INDEX_POLYPGEN_1288.md](../../research/reports/INDEX_POLYPGEN_1288.md)
- **Launcher:** bias_probe.py
- **Raw evidence:** `evidence/tables/bias_probe_polypgen.tsv`, `evidence/tables/bias_probe_polypgen_fct.tsv`, `evidence/runs/index_test_polypgen.txt`, `evidence/runs/index_test_checks.txt` (per-run rows: [runs.tsv](../artifacts/runs.tsv))
- **Commits:** implementation 251def997; results 0721e16fc
- **Related:** [EXP-30](EXP-30.md), [EXP-27](EXP-27.md)

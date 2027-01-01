---
type: experiment
id: EXP-39
title: "Flips against FCT at unseen hospitals: orientation index and Dice"
description: "2027-01-01: \"At unseen hospitals, FCT's masks are steadier than those of flips at equal training cost on Polyp-PVT: 1.36 index points [0.75, 1.98], 6/6, and 1.41 [0.77, ..."
date: 2027-01-01
status: "complete"
hypothesis: "At equal training cost, FCT leaves a lower orientation index than flips on PolypGen."
preregistered: "rule fixed 31 Dec (DEC-42, cdfa2015c, before any row)"
host: "Polyp-PVT, PraNet-V2 (inference only)"
training_split: "1,288 of the 1,450 images of the usual training split"
experiment_arms: [PVT_VANILLA, PVT_FLIP1, PVT_FLIP3X, S3, S3FUP_L80, PRANETV2_VANILLA, PRANETV2_FLIP1, PRANETV2_FLIP3, PRANETV2_S3, PRANETV2_S3FUP_L320]
seeds: "1-6"
primary_metric: "orientation index (Eq. 1), pooled over 1,411 images, paired by seed"
checkpoint_selection: "oracle: best five-set epoch (supervisor rule, D15); PolypGen used for no choice"
compute_matching: "n/a (inference)"
implementation_commit: "cdfa2015c"
result_commit: "f84743df6"
launcher: "run_polypgen_flips.sh"
result_report: research/reports/POLYPGEN_FLIPS_1288.md
report_sha: 26e8c5aed467f89d46d9f080067f94e0ae599449
raw_evidence: [evidence/tables/polypgen_index.tsv, evidence/runs/polypgen_flips.txt]
verdict: "\"At unseen hospitals, FCT's masks are steadier than those of flips at equal training cost on Polyp-PVT: 1.36 index points [0.75, 1.98], 6/6, and 1.41 [0.77, 2.04] with empty masks counted as unstable. On PraNet-V2 the lead is 2.06 [1.31, 2.81], 6/6, but 1.82 [-0.68, 4.31] with that check, so by the rule no claim is made. Dice is level on both networks.\""
supersedes: "none"
related_experiments: [EXP-38, EXP-37, EXP-17]
---

# EXP-39 Flips against FCT at unseen hospitals: orientation index and Dice

**Verdict (quoted from the report):** "At unseen hospitals, FCT's masks are steadier than those of flips at equal training cost on Polyp-PVT: 1.36 index points [0.75, 1.98], 6/6, and 1.41 [0.77, 2.04] with empty masks counted as unstable. On PraNet-V2 the lead is 2.06 [1.31, 2.81], 6/6, but 1.82 [-0.68, 4.31] with that check, so by the rule no claim is made. Dice is level on both networks."

- **Hypothesis:** At equal training cost, FCT leaves a lower orientation index than flips on PolypGen.
- **Pre-registered:** rule fixed 31 Dec (DEC-42, cdfa2015c, before any row)
- **Network and recipe:** Polyp-PVT, PraNet-V2 (inference only)
- **Arms:** `PVT_VANILLA`, `PVT_FLIP1`, `PVT_FLIP3X`, `S3`, `S3FUP_L80`, `PRANETV2_VANILLA`, `PRANETV2_FLIP1`, `PRANETV2_FLIP3`, `PRANETV2_S3`, `PRANETV2_S3FUP_L320`; seeds 1-6
- **Primary metric:** orientation index (Eq. 1), pooled over 1,411 images, paired by seed. **Checkpoint:** oracle: best five-set epoch (supervisor rule, D15); PolypGen used for no choice
- **Compute:** n/a (inference)
- **Report:** [POLYPGEN_FLIPS_1288.md](../../research/reports/POLYPGEN_FLIPS_1288.md)
- **Launcher:** run_polypgen_flips.sh
- **Raw evidence:** `evidence/tables/polypgen_index.tsv`, `evidence/runs/polypgen_flips.txt` (per-run rows: [runs.tsv](../artifacts/runs.tsv))
- **Commits:** implementation cdfa2015c; results f84743df6
- **Related:** [EXP-38](EXP-38.md), [EXP-37](EXP-37.md), [EXP-17](EXP-17.md)

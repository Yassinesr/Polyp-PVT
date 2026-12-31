---
type: experiment
id: EXP-17
title: "PolypGen: FCT against plain flips, both networks"
description: "2026-12-05: PraNet-V2 FCT − plain flips \"+0.57 [−0.18, +1.32], p 0.109, 4/6\" \"No difference shown\"; Polyp-PVT \"+0.11 [−0.50, +0.72], 4/6\" \"No difference shown\"."
date: 2026-12-05
status: "complete"
hypothesis: "FCT beats plain flips on unseen hospitals (PolypGen pooled)."
preregistered: "yes, 4 and 5 Dec, before any PolypGen score of the flip runs"
host: "Polyp-PVT (PVT-v2-b2), AdamW 1e-4, batch 16, 99 epochs; PraNet-V2 (Res2Net-50), Adam 1e-4, batch 8, 29 epochs"
training_split: "1,288 of the 1,450 images of the usual training split"
experiment_arms: [S3LMUP, PVT_FLIP1, PVT_VANILLA, PRANETV2_S3LMUP, PRANETV2_FLIP1, PRANETV2_FLIP3, PRANETV2_VANILLA]
seeds: "1-6"
primary_metric: "PolypGen pooled Dice (1,411 images), paired"
checkpoint_selection: "oracle: best five-set epoch (supervisor rule, D15); PolypGen never used to pick"
compute_matching: "n/a (inference)"
implementation_commit: "not recorded"
result_commit: "3b4e251db"
launcher: "run_fct_vs_flips_polypgen.sh"
result_report: research/reports/FCT_VS_FLIPS_POLYPGEN_1288.md
report_sha: 484753c417fb4719f48938417158daafe9ea2c2a
raw_evidence: [evidence/runs/fct_vs_flips_polypgen.txt]
verdict: "PraNet-V2 FCT − plain flips \"+0.57 [−0.18, +1.32], p 0.109, 4/6\" \"No difference shown\"; Polyp-PVT \"+0.11 [−0.50, +0.72], 4/6\" \"No difference shown\"."
supersedes: "none"
related_experiments: [EXP-06, EXP-15, EXP-16]
---

# EXP-17 PolypGen: FCT against plain flips, both networks

**Verdict (quoted from the report):** PraNet-V2 FCT − plain flips "+0.57 [−0.18, +1.32], p 0.109, 4/6" "No difference shown"; Polyp-PVT "+0.11 [−0.50, +0.72], 4/6" "No difference shown".

- **Hypothesis:** FCT beats plain flips on unseen hospitals (PolypGen pooled).
- **Pre-registered:** yes, 4 and 5 Dec, before any PolypGen score of the flip runs
- **Network and recipe:** Polyp-PVT (PVT-v2-b2), AdamW 1e-4, batch 16, 99 epochs; PraNet-V2 (Res2Net-50), Adam 1e-4, batch 8, 29 epochs
- **Arms:** `S3LMUP`, `PVT_FLIP1`, `PVT_VANILLA`, `PRANETV2_S3LMUP`, `PRANETV2_FLIP1`, `PRANETV2_FLIP3`, `PRANETV2_VANILLA`; seeds 1-6
- **Primary metric:** PolypGen pooled Dice (1,411 images), paired. **Checkpoint:** oracle: best five-set epoch (supervisor rule, D15); PolypGen never used to pick
- **Compute:** n/a (inference)
- **Report:** [FCT_VS_FLIPS_POLYPGEN_1288.md](../../research/reports/FCT_VS_FLIPS_POLYPGEN_1288.md)
- **Launcher:** run_fct_vs_flips_polypgen.sh
- **Raw evidence:** `evidence/runs/fct_vs_flips_polypgen.txt` (per-run rows: [runs.tsv](../artifacts/runs.tsv))
- **Commits:** implementation not recorded; results 3b4e251db
- **Related:** [EXP-06](EXP-06.md), [EXP-15](EXP-15.md), [EXP-16](EXP-16.md)

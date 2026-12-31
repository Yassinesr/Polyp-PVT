---
type: experiment
id: EXP-27
title: "PolypGen for the unweighted FCT"
description: "2026-12-21: \"At PolypGen's six unseen centres the unweighted FCT beats vanilla on every seed of both networks: Polyp-PVT +0.0062 [+0.0020, +0.0104] pooled (6/6), ..."
date: 2026-12-21
status: "complete"
hypothesis: "The unweighted FCT keeps the weighted FCT's 6/6 gain at PolypGen's unseen centres."
preregistered: "yes, 20 Dec (DEC-31: reported whatever it gives); PolypGen scored with your go-ahead"
host: "Polyp-PVT (PVT-v2-b2), AdamW 1e-4, batch 16, 99 epochs; PraNet-V2 (Res2Net-50), Adam 1e-4, batch 8, 29 epochs"
training_split: "1,288 of the 1,450 images of the usual training split"
experiment_arms: [S3FUP_L80, PVT_VANILLA, S3LMUP, PRANETV2_S3FUP_L80, PRANETV2_VANILLA, PRANETV2_S3LMUP]
seeds: "1-6"
primary_metric: "PolypGen pooled Dice, paired"
checkpoint_selection: "oracle: best five-set epoch (supervisor rule, D15) (PolypGen never used to pick)"
compute_matching: "n/a (inference)"
implementation_commit: "run_polypgen.sh"
result_commit: "this commit"
launcher: "run_polypgen.sh"
result_report: research/reports/POLYPGEN_UNWEIGHTED_1288.md
report_sha: 188b98d6b1e0be7b7bdf6c260efa637470be8d31
raw_evidence: [evidence/logs/logs_S3FUP_L80_s*.txt, evidence/logs/logs_PRANETV2_S3FUP_L80_s*.txt]
verdict: "\"At PolypGen's six unseen centres the unweighted FCT beats vanilla on every seed of both networks: Polyp-PVT +0.0062 [+0.0020, +0.0104] pooled (6/6), PraNet-V2 +0.0250 [+0.0052, +0.0447] (6/6). It is level with the weighted FCT (Polyp-PVT -0.0024, 1/6; PraNet-V2 +0.0014, 5/6). Polyp-PVT loses centre C2 (-0.0075, 1/6).\""
supersedes: "none"
related_experiments: [EXP-06, EXP-26]
---

# EXP-27 PolypGen for the unweighted FCT

**Verdict (quoted from the report):** "At PolypGen's six unseen centres the unweighted FCT beats vanilla on every seed of both networks: Polyp-PVT +0.0062 [+0.0020, +0.0104] pooled (6/6), PraNet-V2 +0.0250 [+0.0052, +0.0447] (6/6). It is level with the weighted FCT (Polyp-PVT -0.0024, 1/6; PraNet-V2 +0.0014, 5/6). Polyp-PVT loses centre C2 (-0.0075, 1/6)."

- **Hypothesis:** The unweighted FCT keeps the weighted FCT's 6/6 gain at PolypGen's unseen centres.
- **Pre-registered:** yes, 20 Dec (DEC-31: reported whatever it gives); PolypGen scored with your go-ahead
- **Network and recipe:** Polyp-PVT (PVT-v2-b2), AdamW 1e-4, batch 16, 99 epochs; PraNet-V2 (Res2Net-50), Adam 1e-4, batch 8, 29 epochs
- **Arms:** `S3FUP_L80`, `PVT_VANILLA`, `S3LMUP`, `PRANETV2_S3FUP_L80`, `PRANETV2_VANILLA`, `PRANETV2_S3LMUP`; seeds 1-6
- **Primary metric:** PolypGen pooled Dice, paired. **Checkpoint:** oracle: best five-set epoch (supervisor rule, D15) (PolypGen never used to pick)
- **Compute:** n/a (inference)
- **Report:** [POLYPGEN_UNWEIGHTED_1288.md](../../research/reports/POLYPGEN_UNWEIGHTED_1288.md)
- **Launcher:** run_polypgen.sh
- **Raw evidence:** `evidence/logs/logs_S3FUP_L80_s*.txt`, `evidence/logs/logs_PRANETV2_S3FUP_L80_s*.txt` (per-run rows: [runs.tsv](../artifacts/runs.tsv))
- **Commits:** implementation run_polypgen.sh; results this commit
- **Related:** [EXP-06](EXP-06.md), [EXP-26](EXP-26.md)

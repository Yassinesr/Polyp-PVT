---
type: experiment
id: EXP-06
title: "PolypGen: FCT and its parts, both networks"
description: "2026-11-10: \"Every arm with a consistency term improves pooled PolypGen on all six seeds, from +0.0081 to +0.0100, every 95% interval above 0.\" PraNet-V2: \"FCT improves ..."
date: 2026-11-10
status: "complete"
hypothesis: "FCT improves unseen-hospital Dice (PolypGen pooled, six centres)."
preregistered: "yes for FCT vs vanilla (pooled primary); the other arms exploratory"
host: "Polyp-PVT (PVT-v2-b2), AdamW 1e-4, batch 16, 99 epochs; PraNet-V2 (Res2Net-50), Adam 1e-4, batch 8, 29 epochs"
training_split: "1,288 of the 1,450 images of the usual training split"
experiment_arms: [PVT_VANILLA, S3, S3LM, S3LMUP, S3FUP, S3RELUP, S3LMUP_A05, S3LMUP_A10, S3LMUP_A15, PRANETV2_VANILLA, PRANETV2_S3LMUP]
seeds: "1-6"
primary_metric: "PolypGen pooled Dice (1,411 images), paired"
checkpoint_selection: "oracle: best five-set epoch (supervisor rule, D15); PolypGen never used to pick"
compute_matching: "n/a (inference)"
implementation_commit: "not recorded"
result_commit: "76a5357cc, bb9ad7b8c"
launcher: "run_polypgen.sh"
result_report: research/reports/POLYPGEN_1288.md
report_sha: 767f72760f2916469e492af0ecdcdcf74c3123cc
raw_evidence: [evidence/runs/polypgen_pranetv2_summary.txt]
verdict: "\"Every arm with a consistency term improves pooled PolypGen on all six seeds, from +0.0081 to +0.0100, every 95% interval above 0.\" PraNet-V2: \"FCT improves pooled PolypGen on PraNet-V2 by +0.0236 [+0.0100, +0.0371], on all six seeds\"."
supersedes: "none"
related_experiments: [EXP-07, EXP-18]
---

# EXP-06 PolypGen: FCT and its parts, both networks

**Verdict (quoted from the report):** "Every arm with a consistency term improves pooled PolypGen on all six seeds, from +0.0081 to +0.0100, every 95% interval above 0." PraNet-V2: "FCT improves pooled PolypGen on PraNet-V2 by +0.0236 [+0.0100, +0.0371], on all six seeds".

- **Hypothesis:** FCT improves unseen-hospital Dice (PolypGen pooled, six centres).
- **Pre-registered:** yes for FCT vs vanilla (pooled primary); the other arms exploratory
- **Network and recipe:** Polyp-PVT (PVT-v2-b2), AdamW 1e-4, batch 16, 99 epochs; PraNet-V2 (Res2Net-50), Adam 1e-4, batch 8, 29 epochs
- **Arms:** `PVT_VANILLA`, `S3`, `S3LM`, `S3LMUP`, `S3FUP`, `S3RELUP`, `S3LMUP_A05`, `S3LMUP_A10`, `S3LMUP_A15`, `PRANETV2_VANILLA`, `PRANETV2_S3LMUP`; seeds 1-6
- **Primary metric:** PolypGen pooled Dice (1,411 images), paired. **Checkpoint:** oracle: best five-set epoch (supervisor rule, D15); PolypGen never used to pick
- **Compute:** n/a (inference)
- **Report:** [POLYPGEN_1288.md](../../research/reports/POLYPGEN_1288.md)
- **Launcher:** run_polypgen.sh
- **Raw evidence:** `evidence/runs/polypgen_pranetv2_summary.txt` (per-run rows: [runs.tsv](../artifacts/runs.tsv))
- **Commits:** implementation not recorded; results 76a5357cc, bb9ad7b8c
- **Related:** [EXP-07](EXP-07.md), [EXP-18](EXP-18.md)

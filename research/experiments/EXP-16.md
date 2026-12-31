---
type: experiment
id: EXP-16
title: "Plain flips on Polyp-PVT, and FCT against them"
description: "2026-12-05: Plain flips − vanilla \"+0.03 [−0.64, +0.69], 4/6\" \"No difference shown\"; FCT (S3LMUP) − plain flips \"+0.40 [−0.22, +1.02], 4/6\" \"No difference shown at six ..."
date: 2026-12-05
status: "complete"
hypothesis: "Plain flips beat vanilla on Polyp-PVT; FCT beats plain flips."
preregistered: "yes, 4 Dec (flips − vanilla before any run; FCT − flips after launch, before any run finished)"
host: "Polyp-PVT (PVT-v2-b2), AdamW 1e-4, batch 16, 99 epochs"
training_split: "1,288 of the 1,450 images of the usual training split"
experiment_arms: [PVT_FLIP1, PVT_VANILLA, S3LMUP]
seeds: "1-6"
primary_metric: "five-set mean over the last 10 evaluations, no epoch picked"
checkpoint_selection: "last 10 (primary); in-domain and oracle secondary"
compute_matching: "stock: 81 batches of 16 per epoch"
implementation_commit: "not recorded"
result_commit: "3952fcefe"
launcher: "run_pvt_flips.sh"
result_report: research/reports/PVT_FLIPS_1288.md
report_sha: fe2a4405fd7376c986448c32249b8be21b7e496e
raw_evidence: [evidence/logs/logs_PVT_FLIP1_s*.txt, evidence/runs/pvt_flips_summary.txt, evidence/runs/pvtflips_gpu0.out, evidence/runs/pvtflips_gpu1.out, evidence/runs/pvtflips_s2.out, evidence/runs/pvtflips_s3.out]
verdict: "Plain flips − vanilla \"+0.03 [−0.64, +0.69], 4/6\" \"No difference shown\"; FCT (S3LMUP) − plain flips \"+0.40 [−0.22, +1.02], 4/6\" \"No difference shown at six seeds\"."
supersedes: "none"
related_experiments: [EXP-15, EXP-17]
---

# EXP-16 Plain flips on Polyp-PVT, and FCT against them

**Verdict (quoted from the report):** Plain flips − vanilla "+0.03 [−0.64, +0.69], 4/6" "No difference shown"; FCT (S3LMUP) − plain flips "+0.40 [−0.22, +1.02], 4/6" "No difference shown at six seeds".

- **Hypothesis:** Plain flips beat vanilla on Polyp-PVT; FCT beats plain flips.
- **Pre-registered:** yes, 4 Dec (flips − vanilla before any run; FCT − flips after launch, before any run finished)
- **Network and recipe:** Polyp-PVT (PVT-v2-b2), AdamW 1e-4, batch 16, 99 epochs
- **Arms:** `PVT_FLIP1`, `PVT_VANILLA`, `S3LMUP`; seeds 1-6
- **Primary metric:** five-set mean over the last 10 evaluations, no epoch picked. **Checkpoint:** last 10 (primary); in-domain and oracle secondary
- **Compute:** stock: 81 batches of 16 per epoch
- **Report:** [PVT_FLIPS_1288.md](../../research/reports/PVT_FLIPS_1288.md)
- **Launcher:** run_pvt_flips.sh
- **Raw evidence:** `evidence/logs/logs_PVT_FLIP1_s*.txt`, `evidence/runs/pvt_flips_summary.txt`, `evidence/runs/pvtflips_gpu0.out`, `evidence/runs/pvtflips_gpu1.out`, `evidence/runs/pvtflips_s2.out`, `evidence/runs/pvtflips_s3.out` (per-run rows: [runs.tsv](../artifacts/runs.tsv))
- **Commits:** implementation not recorded; results 3952fcefe
- **Related:** [EXP-15](EXP-15.md), [EXP-17](EXP-17.md)

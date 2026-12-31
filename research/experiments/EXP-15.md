---
type: experiment
id: EXP-15
title: "Plain flips and eight orientations at stock cost (PraNet-V2)"
description: "2026-12-04: FLIP1 − vanilla \"+3.01 [+2.33, +3.69], 6/6\" \"Met: flips help at no extra cost\"; ROT8 − FLIP1 \"+0.44 [−0.62, +1.50], 4/6\" \"No difference shown at six seeds\". ..."
date: 2026-12-04
status: "complete"
hypothesis: "Plain random flips at the stock cost beat vanilla; eight orientations beat plain flips."
preregistered: "yes, 3 Dec (header of run_pranetv2_orient.sh)"
host: "PraNet-V2 (Res2Net-50), Adam 1e-4, batch 8, 29 epochs"
training_split: "1,288 of the 1,450 images of the usual training split"
experiment_arms: [PRANETV2_FLIP1, PRANETV2_ROT8, PRANETV2_VANILLA, PRANETV2_FLIP3]
seeds: "1-6"
primary_metric: "five-set mean over the last 10 evaluations, no epoch picked"
checkpoint_selection: "last 10 (primary); in-domain and oracle secondary"
compute_matching: "stock: 161 batches of 8 per epoch"
implementation_commit: "not recorded"
result_commit: "a50f67d2d"
launcher: "run_pranetv2_orient.sh"
result_report: research/reports/ORIENT_1288.md
report_sha: 0bc9d6c25ec858175965634400e21538199524bc
raw_evidence: [evidence/logs/logs_PRANETV2_FLIP1_s*.txt, evidence/logs/logs_PRANETV2_ROT8_s*.txt, evidence/runs/pranetv2_orient_summary.txt, evidence/runs/orient_gpu0.out]
verdict: "FLIP1 − vanilla \"+3.01 [+2.33, +3.69], 6/6\" \"Met: flips help at no extra cost\"; ROT8 − FLIP1 \"+0.44 [−0.62, +1.50], 4/6\" \"No difference shown at six seeds\". Secondary, picked on Kvasir + ClinicDB: \"five-set +1.45 [−0.72, +3.62]\"."
supersedes: "none"
related_experiments: [EXP-14, EXP-16, EXP-17]
---

# EXP-15 Plain flips and eight orientations at stock cost (PraNet-V2)

**Verdict (quoted from the report):** FLIP1 − vanilla "+3.01 [+2.33, +3.69], 6/6" "Met: flips help at no extra cost"; ROT8 − FLIP1 "+0.44 [−0.62, +1.50], 4/6" "No difference shown at six seeds". Secondary, picked on Kvasir + ClinicDB: "five-set +1.45 [−0.72, +3.62]".

- **Hypothesis:** Plain random flips at the stock cost beat vanilla; eight orientations beat plain flips.
- **Pre-registered:** yes, 3 Dec (header of run_pranetv2_orient.sh)
- **Network and recipe:** PraNet-V2 (Res2Net-50), Adam 1e-4, batch 8, 29 epochs
- **Arms:** `PRANETV2_FLIP1`, `PRANETV2_ROT8`, `PRANETV2_VANILLA`, `PRANETV2_FLIP3`; seeds 1-6
- **Primary metric:** five-set mean over the last 10 evaluations, no epoch picked. **Checkpoint:** last 10 (primary); in-domain and oracle secondary
- **Compute:** stock: 161 batches of 8 per epoch
- **Report:** [ORIENT_1288.md](../../research/reports/ORIENT_1288.md)
- **Launcher:** run_pranetv2_orient.sh
- **Raw evidence:** `evidence/logs/logs_PRANETV2_FLIP1_s*.txt`, `evidence/logs/logs_PRANETV2_ROT8_s*.txt`, `evidence/runs/pranetv2_orient_summary.txt`, `evidence/runs/orient_gpu0.out` (per-run rows: [runs.tsv](../artifacts/runs.tsv))
- **Commits:** implementation not recorded; results a50f67d2d
- **Related:** [EXP-14](EXP-14.md), [EXP-16](EXP-16.md), [EXP-17](EXP-17.md)

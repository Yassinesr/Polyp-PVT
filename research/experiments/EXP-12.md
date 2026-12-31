---
type: experiment
id: EXP-12
title: "In-domain re-pick: epochs chosen without the unseen sets"
description: "2026-12-02: \"PraNet-V2: FCT's unseen-set gain does not need test-set picking.\" \"Polyp-PVT: FCT's unseen-set gain depends on picking epochs on the test sets.\""
date: 2026-12-02
status: "complete"
hypothesis: "FCT's unseen-set gains survive picking the epoch on Kvasir + ClinicDB only."
preregistered: "yes (rule fixed before the script was first run); a reporting check, not a new test"
host: "Polyp-PVT (PVT-v2-b2), AdamW 1e-4, batch 16, 99 epochs; PraNet-V2 (Res2Net-50), Adam 1e-4, batch 8, 29 epochs"
training_split: "1,288 of the 1,450 images of the usual training split"
experiment_arms: [PVT_VANILLA, S3, S3LMUP, PRANETV2_VANILLA, PRANETV2_S3, PRANETV2_S3LMUP]
seeds: "1-6"
primary_metric: "unseen mean (ColonDB, CVC-300, ETIS) from logged per-epoch Dice"
checkpoint_selection: "in-domain pick, oracle and last 10 compared"
compute_matching: "n/a (log analysis)"
implementation_commit: "not recorded"
result_commit: "not recorded"
launcher: "indomain_pick.py"
result_report: research/reports/INDOMAIN_PICK_1288.md
report_sha: 13818c07d5af631cf389946e1c602eeeabbc25ac
raw_evidence: [evidence/tables/indomain_pick.txt, evidence/logs/logs_*_s*.txt]
verdict: "\"PraNet-V2: FCT's unseen-set gain does not need test-set picking.\" \"Polyp-PVT: FCT's unseen-set gain depends on picking epochs on the test sets.\""
supersedes: "none"
related_experiments: [EXP-01, EXP-09]
---

# EXP-12 In-domain re-pick: epochs chosen without the unseen sets

**Verdict (quoted from the report):** "PraNet-V2: FCT's unseen-set gain does not need test-set picking." "Polyp-PVT: FCT's unseen-set gain depends on picking epochs on the test sets."

- **Hypothesis:** FCT's unseen-set gains survive picking the epoch on Kvasir + ClinicDB only.
- **Pre-registered:** yes (rule fixed before the script was first run); a reporting check, not a new test
- **Network and recipe:** Polyp-PVT (PVT-v2-b2), AdamW 1e-4, batch 16, 99 epochs; PraNet-V2 (Res2Net-50), Adam 1e-4, batch 8, 29 epochs
- **Arms:** `PVT_VANILLA`, `S3`, `S3LMUP`, `PRANETV2_VANILLA`, `PRANETV2_S3`, `PRANETV2_S3LMUP`; seeds 1-6
- **Primary metric:** unseen mean (ColonDB, CVC-300, ETIS) from logged per-epoch Dice. **Checkpoint:** in-domain pick, oracle and last 10 compared
- **Compute:** n/a (log analysis)
- **Report:** [INDOMAIN_PICK_1288.md](../../research/reports/INDOMAIN_PICK_1288.md)
- **Launcher:** indomain_pick.py
- **Raw evidence:** `evidence/tables/indomain_pick.txt`, `evidence/logs/logs_*_s*.txt` (per-run rows: [runs.tsv](../artifacts/runs.tsv))
- **Commits:** implementation not recorded; results not recorded
- **Related:** [EXP-01](EXP-01.md), [EXP-09](EXP-09.md)

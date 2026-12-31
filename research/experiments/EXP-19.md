---
type: experiment
id: EXP-19
title: "Gate A: is the polyp brightness cue a shortcut?"
description: "2026-12-07: \"GATE A: STOP.\" Both networks: \"D1 only: brightness is a valid cue here, not a shortcut. STOP\". D1 +10.60 [+8.79, +12.40] (PraNet-V2), +4.38 [+3.02, +5.73] ..."
date: 2026-12-07
status: "complete"
hypothesis: "The networks use the polyp brightness bump as a shortcut (a bare bright bump fools them), which a training-time shading swap could remove."
preregistered: "yes, 7 Dec (rule in the header of gate_a_shading_probe.py, revised in 5995de76b before any run)"
host: "Polyp-PVT (PVT-v2-b2), AdamW 1e-4, batch 16, 99 epochs; PraNet-V2 (Res2Net-50), Adam 1e-4, batch 8, 29 epochs (checkpoints, inference only)"
training_split: "1,288 of the 1,450 images of the usual training split"
experiment_arms: [PVT_VANILLA, PRANETV2_VANILLA]
seeds: "1-6"
primary_metric: "D1 Dice(exaggerate) - Dice(flatten) on bright polyps; D2 new hits of a round bright vs dark bump at a background site"
checkpoint_selection: "oracle: best five-set epoch (supervisor rule, D15)"
compute_matching: "n/a (inference)"
implementation_commit: "5995de76b"
result_commit: "bb32035dc"
launcher: "gate_a_shading_probe.py"
result_report: research/reports/GATE_A_SHADING_1288.md
report_sha: d43b19cdc95b9ce26e831d9f13278ab568568c41
raw_evidence: [evidence/runs/gate_a.csv, evidence/runs/gate_a_summary.txt]
verdict: "\"GATE A: STOP.\" Both networks: \"D1 only: brightness is a valid cue here, not a shortcut. STOP\". D1 +10.60 [+8.79, +12.40] (PraNet-V2), +4.38 [+3.02, +5.73] (Polyp-PVT); round bright bump new hits 0.2% on both."
supersedes: "none"
related_experiments: [EXP-06, EXP-07]
---

# EXP-19 Gate A: is the polyp brightness cue a shortcut?

**Verdict (quoted from the report):** "GATE A: STOP." Both networks: "D1 only: brightness is a valid cue here, not a shortcut. STOP". D1 +10.60 [+8.79, +12.40] (PraNet-V2), +4.38 [+3.02, +5.73] (Polyp-PVT); round bright bump new hits 0.2% on both.

- **Hypothesis:** The networks use the polyp brightness bump as a shortcut (a bare bright bump fools them), which a training-time shading swap could remove.
- **Pre-registered:** yes, 7 Dec (rule in the header of gate_a_shading_probe.py, revised in 5995de76b before any run)
- **Network and recipe:** Polyp-PVT (PVT-v2-b2), AdamW 1e-4, batch 16, 99 epochs; PraNet-V2 (Res2Net-50), Adam 1e-4, batch 8, 29 epochs (checkpoints, inference only)
- **Arms:** `PVT_VANILLA`, `PRANETV2_VANILLA`; seeds 1-6
- **Primary metric:** D1 Dice(exaggerate) - Dice(flatten) on bright polyps; D2 new hits of a round bright vs dark bump at a background site. **Checkpoint:** oracle: best five-set epoch (supervisor rule, D15)
- **Compute:** n/a (inference)
- **Report:** [GATE_A_SHADING_1288.md](../../research/reports/GATE_A_SHADING_1288.md)
- **Launcher:** gate_a_shading_probe.py
- **Raw evidence:** `evidence/runs/gate_a.csv`, `evidence/runs/gate_a_summary.txt` (per-run rows: [runs.tsv](../artifacts/runs.tsv))
- **Commits:** implementation 5995de76b; results bb32035dc
- **Related:** [EXP-06](EXP-06.md), [EXP-07](EXP-07.md)

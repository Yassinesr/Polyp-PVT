---
type: experiment
id: EXP-20
title: "Origin of the flip asymmetry: random-weight and vanilla controls"
description: "2026-12-14: Polyp-PVT: pretraining ratio 23.39 (h) / 21.94 (v) -> \"created by pretraining\"; vanilla share 0.81 / 0.88 -> inherited. PraNet-V2: ratio 0.88 / 1.35 -> ..."
date: 2026-12-14
status: "complete"
hypothesis: "The middle-stage flip asymmetry (EXP-11) is in the ImageNet weights rather than the architecture, and is present in the vanilla networks."
preregistered: "yes, 14 Dec (rules in the header of feature_flip_gap.py, 300b41cb0, before either control was measured)"
host: "Polyp-PVT (PVT-v2-b2), AdamW 1e-4, batch 16, 99 epochs; PraNet-V2 (Res2Net-50), Adam 1e-4, batch 8, 29 epochs (backbones, inference only)"
training_split: "1,288 of the 1,450 images of the usual training split"
experiment_arms: [IMAGENET, RANDOM, PVT_VANILLA, S3, PRANETV2_VANILLA, PRANETV2_S3]
seeds: "1-6 (random weights: 3 initialisations)"
primary_metric: "stage-3 non-remappable excess (map gap - map floor); vanilla share and pretraining ratio"
checkpoint_selection: "oracle: best five-set epoch (supervisor rule, D15)"
compute_matching: "n/a (inference)"
implementation_commit: "300b41cb0"
result_commit: "e59d80dcc"
launcher: "feature_flip_gap.py --imagenet --random 3"
result_report: research/reports/FEATURE_CONTROLS_1288.md
report_sha: f4a3d3d505f9c4ab1ff203ffbb3806d5bc88ebe4
raw_evidence: [evidence/runs/feature_controls_pvt.txt, evidence/runs/feature_controls_pranetv2.txt, evidence/runs/feature_controls.tsv]
verdict: "Polyp-PVT: pretraining ratio 23.39 (h) / 21.94 (v) -> \"created by pretraining\"; vanilla share 0.81 / 0.88 -> inherited. PraNet-V2: ratio 0.88 / 1.35 -> \"left as in random weights\"; \"pretraining removed more of the left-right than the upside-down asymmetry\"; vanilla share 0.60 (h, learned) / 0.89 (v, inherited)."
supersedes: "none"
related_experiments: [EXP-10, EXP-11]
---

# EXP-20 Origin of the flip asymmetry: random-weight and vanilla controls

**Verdict (quoted from the report):** Polyp-PVT: pretraining ratio 23.39 (h) / 21.94 (v) -> "created by pretraining"; vanilla share 0.81 / 0.88 -> inherited. PraNet-V2: ratio 0.88 / 1.35 -> "left as in random weights"; "pretraining removed more of the left-right than the upside-down asymmetry"; vanilla share 0.60 (h, learned) / 0.89 (v, inherited).

- **Hypothesis:** The middle-stage flip asymmetry (EXP-11) is in the ImageNet weights rather than the architecture, and is present in the vanilla networks.
- **Pre-registered:** yes, 14 Dec (rules in the header of feature_flip_gap.py, 300b41cb0, before either control was measured)
- **Network and recipe:** Polyp-PVT (PVT-v2-b2), AdamW 1e-4, batch 16, 99 epochs; PraNet-V2 (Res2Net-50), Adam 1e-4, batch 8, 29 epochs (backbones, inference only)
- **Arms:** `IMAGENET`, `RANDOM`, `PVT_VANILLA`, `S3`, `PRANETV2_VANILLA`, `PRANETV2_S3`; seeds 1-6 (random weights: 3 initialisations)
- **Primary metric:** stage-3 non-remappable excess (map gap - map floor); vanilla share and pretraining ratio. **Checkpoint:** oracle: best five-set epoch (supervisor rule, D15)
- **Compute:** n/a (inference)
- **Report:** [FEATURE_CONTROLS_1288.md](../../research/reports/FEATURE_CONTROLS_1288.md)
- **Launcher:** feature_flip_gap.py --imagenet --random 3
- **Raw evidence:** `evidence/runs/feature_controls_pvt.txt`, `evidence/runs/feature_controls_pranetv2.txt`, `evidence/runs/feature_controls.tsv` (per-run rows: [runs.tsv](../artifacts/runs.tsv))
- **Commits:** implementation 300b41cb0; results e59d80dcc
- **Related:** [EXP-10](EXP-10.md), [EXP-11](EXP-11.md)

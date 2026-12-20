---
type: decision
id: DEC-31
tracker_id: D31
date: 2026-12-20
description: "PraNet-V2 with the unweighted consistency, six seeds, at the λ DEC-30 picks on Polyp-PVT; and an eight-orientation bias probe."
status: "Decided (you); runs pending"
---

# DEC-31 (tracker D31) Unweighted FCT on PraNet-V2; eight-orientation probe

- **Date:** 2026-12-20
- **Why:** FCT is being reframed without the label-aware weight ([EXP-22](../experiments/EXP-22.md): the weight adds no measurable Dice on Polyp-PVT). PraNet-V2's FCT numbers were all run with the weight.
- **Runs:** `PRANETV2_S3FUP_L<λ>_s1-6` (`UNW_LAMBDA=<λ> SEED=<n> bash run_1288.sh pranetv2_s3fup`): PraNet-V2's recipe, `--fct_weit 0 --fct_up 1`, as S3FUP on Polyp-PVT. Best five-set epoch.
- **λ, fixed before any run:** the λ that [DEC-30](DEC-30.md) gives Table 3's unweighted row (the best of 0.5-8 on Polyp-PVT, official evaluator). Not tuned on PraNet-V2. Applied 20 Dec: λ = 8 (DEC-30), runs `PRANETV2_S3FUP_L80_s1-6`.
- **Reported:** paired five-set Dice against `PRANETV2_VANILLA` (Table 2) and against `PRANETV2_S3LMUP` (whether the weight matters on PraNet-V2), mean and seeds won, whatever they give. PolypGen for these runs only with your go-ahead.
- **Probe (descriptive, inference only):** `orient_gap.py`, mask change under all seven non-trivial orientations of the square (flips, quarter and half turns, transposes), vanilla checkpoints of every audited network ([EXP-24](../experiments/EXP-24.md)) that the server can still load.
- **Status:** Decided (you); runs pending
- **Source:** run_1288.sh (`pranetv2_s3fup`), orient_gap.py

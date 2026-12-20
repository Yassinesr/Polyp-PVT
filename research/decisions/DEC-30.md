---
type: decision
id: DEC-30
tracker_id: D30
date: 2026-12-18
description: "Unweighted consistency at λ 4 and 8, and FCT at λ 4, pre-registered: does the unweighted pull keep rising past FCT?"
status: "Decided (you); applied 20 Dec"
---

# DEC-30 (tracker D30) Higher λ for unweighted consistency and FCT

- **Date:** 2026-12-18
- **Why:** unweighted consistency rose with λ (0.5: 0.8688, 1: 0.8696, 2: 0.8706) and at λ = 2 sits 0.0002 under FCT ([EXP-22](../experiments/EXP-22.md)). Whether it keeps rising decides what the paper can say about the label-aware weight.
- **Runs:** S3FUP_L40 (λ 4), S3FUP_L80 (λ 8), S3LMUP_L40 (FCT at λ 4, so both grids reach 4). Polyp-PVT, FCT's recipe, six seeds, best five-set epoch; `run_consistency.sh unweighted_high` and `fct_high`.
- **Rules, fixed before any run:**
  1. Table 3's unweighted row reports its best λ over 0.5-8 by six-seed five-set mean (official evaluator).
  2. FCT's row stays at λ 0.5, its setting before any sweep; FCT at λ 4 joins EXP-04's sweep in the supplement.
  3. If the unweighted row's mean is above FCT's, the paper drops "the label-aware weight adds Dice" and keeps only what the λ curves show (where each arm peaks and how flat it is). If it is at or below FCT's, the weight's claim is "the same gain at the default λ, flat over λ 0.25-4, where the unweighted pull needs λ ≥ 2".
- **Outcome (20 Dec, [CONSISTENCY_FOLLOWUPS_1288](../reports/CONSISTENCY_FOLLOWUPS_1288.md)):** best unweighted λ = 8 (0.8713), above FCT's 0.8708 (+0.0005, 4/6): rule 3's first branch, the paper drops "the label-aware weight adds Dice". FCT at λ 4: 0.8714. Table 3's unweighted row reports λ = 8.
- **Status:** Decided (you); applied 20 Dec
- **Source:** run_consistency.sh

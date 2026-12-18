---
type: decision
id: DEC-29
tracker_id: D29
date: 2026-12-15
description: "Consistency-loss follow-ups on Polyp-PVT: unweighted λ sweep, then focal consistency if needed; the pull between flipped views."
status: "Decided; applied 18 Dec"
---

# DEC-29 (tracker D29) Unweighted λ sweep, focal consistency, pull between flipped views

- **Date:** 2026-12-15
- **Why:** in the dissection (Table 3), unweighted consistency (S3FUP, 86.89) sits 0.03 below the three supervised views without consistency (S3, 86.92). FCT's λ was chosen from a sweep (EXP-04: 0.25, 0.5, 1, 2), but the unweighted arm only ran at λ = 0.5.
- **Code:** `Train_noaug.py` `--fct_focal`, `--fct_pair_weight`; checked against an independent implementation in `test_fct_step.py`. Launcher: `run_consistency.sh`. All runs use Polyp-PVT, six seeds, FCT's recipe, and the best five-set epoch.
- **Step 1, unweighted λ sweep:** S3FUP_L10 and S3FUP_L20, the values of FCT's grid (EXP-04) above 0.5. λ = 0.25 is not run: as λ goes to 0 the arm becomes the three views (S3), so 0.25 cannot tell whether the unweighted pull was too weak. The unweighted row of Table 3 reports its best λ (0.5, 1 or 2) by six-seed five-set mean, and says so. FCT's row stays at λ = 0.5. Every λ run goes in the supplement.
- **Order (one GPU):** WDNet vanilla s1 (DEC-28; independent of this decision), then S3LMUP_PAIR seeds 1-6 (it can change the method, so it comes first), then the unweighted sweep seeds 1-6.
- **Step 2, focal consistency, only if step 1's best λ is still at or below three views (S3) on the six-seed mean:** S3FUP_FOC2, unweighted consistency at that λ, with each pixel's pull scaled by |p_f − p_o|² over its per-image mean. It uses no label. Reported as its own row, whatever it gives.
- **Pull between flipped views:** S3LMUP_PAIR, FCT plus a pull of each flipped view toward the other flipped view, with the lag-or-margin weight and the same weight as the pull toward the upright view (0.5). Paired against S3LMUP on six seeds. It becomes part of FCT only if its six-seed mean five-set Dice is above S3LMUP's. If it does, the PraNet-V2 and WDNet FCT runs are redone with it before the paper reports them. Otherwise it is reported as tried.
- **Outcome (18 Dec, [EXP-22](../experiments/EXP-22.md), [EXP-23](../experiments/EXP-23.md)):** the pull between flipped views does not join FCT (-0.0020, 2/6). The best unweighted λ is 2 (0.8706, above the three views), so Table 3's unweighted row reports λ = 2 and the focal step is not run.
- **Status:** Decided; applied 18 Dec
- **Source:** run_consistency.sh, Train_noaug.py, test_fct_step.py

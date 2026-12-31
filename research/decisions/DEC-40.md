---
type: decision
id: DEC-40
tracker_id: D40
date: 2026-12-29
description: "Can more flip augmentation replace consistency? Plain flips at three and six times the training against FCT, and a stronger consistency pull on PraNet-V2 chosen on held-out validation images; rules fixed before any run."
status: "Part 1 applied 31 Dec: flips stop short on both networks; part 2 dropped by the author before any run"
---

# DEC-40 (tracker D40) Can more flips replace consistency?

- **Date:** 2026-12-29
- **Why:** the author's framing (29 Dec, [note](../notes/2026-12-29_consistency_framing.md)): an ideal model gives the same mask for every orientation; flips show it more orientations, but only consistency tells it that they must agree. If so, more flips should level off above FCT. Two simulated reviewers independently asked for flips at FCT's training cost.
- **Known before this record** (index, five-set mean, six seeds): Polyp-PVT plain flips 8.03, three views without consistency 7.79, flips with rotation at 3x 6.94, FCT 6.25. PraNet-V2 plain flips 11.42, three views 10.08, **flips at 3x 9.77, FCT 9.84**. On PraNet-V2 the claim therefore fails today at lambda = 8, which was carried over from Polyp-PVT and never tuned there. No plain-flips run at 3x on Polyp-PVT, none beyond 3x, and no PraNet-V2 run above lambda = 8 exists.
- **Part 1, equal cost:** `PVT_FLIP3X` (plain flips, 297 epochs, 99 evaluations), seeds 1-6. `PRANETV2_S3FUP_L160` and `L320` (lambda 16 and 32), seeds 1-3, then seeds 4-6 of the chosen one. PraNet-V2's flips at 3x exist (`PRANETV2_FLIP3`).
- **Choice of lambda on PraNet-V2:** on the 162 held-out images of `ValidationDataset`, used for no training, selection or test: the lowest mean index among 8, 16 and 32 (seeds 1-3) whose Dice there is at most 0.5 points below lambda 8's (`lambda_pick.py`). Reported whatever it is.
- **Part 2, more than equal cost:** plain flips at six times the training, seeds 1-6 (`PVT_FLIP6X`, 594 epochs; `PRANETV2_FLIP6X`, three passes per step, 174 epochs). Run only if part 1 gives "flips stop short" on at least one network.
- **Measure:** orientation index, mean of the five test sets, best five-set epoch, paired by seed; the last epoch as a check (FCT's last epochs exist). Dice beside it.
- **Rules** (`_tools/ceiling_analysis.py`), per network and part:
  - *Flips stop short:* the index of plain flips minus FCT's is above 0 (95% interval over seeds), and FCT's Dice is at most 0.5 points lower on average.
  - *Best epoch only:* as above, but the last epoch points the other way. Not claimed.
  - *Lower index, but Dice lost;* *flips beat FCT* (interval below 0); otherwise *not shown*.
- **What it means for the paper, fixed now:**
  - Stop short on both networks in both parts: consistency is the hero, "flips help but level off; consistency goes further".
  - On both networks at equal cost only: the claim is limited to equal cost, and part 2 is reported.
  - On Polyp-PVT only: the claim names Polyp-PVT, and PraNet-V2's result is stated beside it.
  - On neither: the present framing stays (the bias and its cause lead; flips are the remedy).
- **Limits, stated now:** two networks; the index covers the two flips, not rotation; lambda = 8 on Polyp-PVT was chosen on the five test sets by Dice, not on the validation images. PolypGen is not used here.
- **Status:** Part 1 applied 31 Dec: flips stop short on both networks; part 2 dropped by the author before any run
- **Outcome, part 1:** [EXP-37](../experiments/EXP-37.md). Lambda 32 chosen on PraNet-V2. Part 2 was allowed by the rule and dropped by the author on 31 Dec before any run: Polyp-PVT, the main network, already has flips at 3x. The claim is therefore limited to equal training cost.
- **Source:** run_ceiling.sh, lambda_pick.py, mix_probe.py, _tools/ceiling_analysis.py

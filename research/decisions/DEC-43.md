---
type: decision
id: DEC-43
tracker_id: D43
date: 2026-12-31
description: "Polyp-PVT's lambda is chosen again, on the 162 held-out validation images among the strengths already trained; the paper uses the one the rule picks."
status: "Decided (you); run pending"
---

# DEC-43 (tracker D43) Polyp-PVT's lambda, chosen without the test sets

- **Date:** 2026-12-31
- **Why:** lambda 8 on Polyp-PVT was chosen by Dice on the five test sets. PraNet-V2's was chosen on validation images ([DEC-40](DEC-40.md)). A mock review asked for the same on Polyp-PVT.
- **Candidates:** 0.5, 1, 2, 4 and 8, six seeds each, all already trained. No new training.
- **Images:** the 162 of `ValidationDataset`, used for no training, no epoch choice and no test.
- **Rule:** the lowest mean orientation index among the strengths whose mean Dice there is at most 0.5 points below the best strength's. Stricter than DEC-40, which compared with lambda 8's Dice; PraNet-V2's choice of 32 also satisfies this rule, having both the best Dice and the lowest index.
- **Epoch:** the last one, so that no test image enters the choice; the best epoch if any of the 30 runs did not keep its last. Both are reported.
- **Then:** the paper uses the strength the rule picks, on every table, whatever that does to the results. If it is 8, no number changes and the paper says how 8 was chosen, the first choice on the test sets included.
- **Limit, stated now:** the choice comes after the test results of all five strengths are known, and 8 is the strongest that was trained. If 8 is picked, a stronger one may be better still.
- **Analysis:** `_tools/lambda_pvt.py`, committed with this record.
- **Status:** Decided (you); run pending
- **Source:** run_lambda_pvt.sh

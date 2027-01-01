---
type: decision
id: DEC-43
tracker_id: D43
date: 2026-12-31
description: "Polyp-PVT's lambda is chosen again, on the 162 held-out validation images among seven strengths from 0.5 to 32; the paper uses the one the rule picks."
status: "Applied 1 Jan 2027: lambda 8 stays (level with 16); no number changes"
---

# DEC-43 (tracker D43) Polyp-PVT's lambda, chosen without the test sets

- **Date:** 2026-12-31
- **Why:** lambda 8 on Polyp-PVT was chosen by Dice on the five test sets. PraNet-V2's was chosen on validation images ([DEC-40](DEC-40.md)). A mock review asked for the same on Polyp-PVT.
- **Candidates:** 0.5, 1, 2, 4 and 8, already trained, and 16 and 32, added the same day at the author's request before any validation row had been seen. 16 and 32 are trained as 8 was (`run_consistency.sh`, only `--fct_weight` differs), seeds 1-3. The choice uses seeds 1-3 of all seven, as DEC-40 did.
- **Images:** the 162 of `ValidationDataset`, used for no training, no epoch choice and no test.
- **Rule:** the lowest mean orientation index among the strengths whose mean Dice there is at most 0.5 points below the best strength's. Stricter than DEC-40, which compared with lambda 8's Dice; PraNet-V2's choice of 32 also satisfies this rule, having both the best Dice and the lowest index.
- **Epoch:** the last one, so that no test image enters the choice; the best epoch if any of the 21 runs did not keep its last. Both are reported.
- **Then:** the paper uses the strength the rule picks, in every table, whatever that does to the results. If it is 8, no number changes, and the paper says how 8 was chosen, the first choice on the test sets included. If it is 16 or 32, seeds 4-6 are trained, and Dice, index, bias and PolypGen are measured again for it.
- **Limits, stated now:** the choice comes after the test results of 0.5 to 8 are known. 32 is the strongest strength tried on either network; no stronger one is tried after this.
- **Test sets:** 16 and 32 are also probed on the five test sets (`lambda_pvt_test_16.tsv`, `lambda_pvt_test_32.tsv`), for the figure; those rows play no part in the choice.
- **Order, 1 Jan 2027:** 32 is measured before 16 is trained, at the author's request. 0.5 to 8 had been seen by then. The rule is unchanged and is applied once all seven are in.
- **Analysis:** `_tools/lambda_pvt.py`, committed with this record.
- **Status:** Applied 1 Jan 2027: lambda 8 stays (level with 16); no number changes
- **Outcome:** [EXP-40](../experiments/EXP-40.md)
- **Source:** run_consistency.sh (`unweighted16`, `unweighted32`), run_lambda_pvt.sh

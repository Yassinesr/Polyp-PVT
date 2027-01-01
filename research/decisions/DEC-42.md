---
type: decision
id: DEC-42
tracker_id: D42
date: 2026-12-31
description: "Flips against FCT on PolypGen, Dice and orientation index, on both networks; to be reported in the paper whichever way it turns out. Replaces the decision to keep flips' PolypGen results out."
status: "Applied 1 Jan 2027: steadier masks than flips on Polyp-PVT; no claim on PraNet-V2; Dice level on both"
---

# DEC-42 (tracker D42) Flips on PolypGen are measured and reported

- **Date:** 2026-12-31
- **Why:** a mock review asked for flips on PolypGen. They had been scored and kept out of the paper by the author's decision; the author now reports them. PolypGen opened with your go-ahead (31 Dec).
- **Known before this run:** PraNet-V2's FCT (lambda 32) is level with equal-cost flips in Dice there (0.00 [-1.01, 1.01]) and not shown ahead of plain flips (+0.47 [-0.39, 1.33]); Polyp-PVT's FCT is about 0.1 below plain flips. FCT's index is below vanilla's (seeds 4-6, [EXP-31](../experiments/EXP-31.md)).
- **Not known:** Polyp-PVT's equal-cost flips (`PVT_FLIP3X`) in Dice; the index of any flips or three-view run there.
- **Primary:** orientation index as in the paper (Eq. 1), pooled over the 1,411 images, equal-cost flips minus FCT, six seeds paired, 95% t interval, each network on its own. The paper may say FCT gives steadier masks than flips at unseen hospitals only for a network whose interval lies above 0.
- **Check:** the same with an empty upright mask counted as 1 ([DEC-34](DEC-34.md)). If the two versions disagree on a network, the paper says so and makes no claim for it.
- **Secondary, reported whatever they give:** official Dice of FCT against flips and equal-cost flips; index against vanilla, flips and three views; Dice in the worst orientation.
- **Analysis:** `_tools/polypgen_flips.py`, committed with this record. Best epochs, which PolypGen never picked.
- **Status:** Applied 1 Jan 2027: steadier masks than flips on Polyp-PVT; no claim on PraNet-V2; Dice level on both
- **Outcome:** [EXP-39](../experiments/EXP-39.md)
- **Source:** run_polypgen_flips.sh

---
type: decision
id: DEC-41
tracker_id: D41
date: 2026-12-31
description: "Final scores for the consistency-led paper: PraNet-V2's FCT at lambda 32 on the five sets and PolypGen, and equal-cost flips on Polyp-PVT; comparisons fixed before scoring."
status: "Applied 31 Dec: FCT ahead of vanilla on both networks; ahead of equal-cost flips in Dice on Polyp-PVT only"
---

# DEC-41 (tracker D41) Final scores for the consistency-led paper

- **Date:** 2026-12-31
- **Why:** [DEC-40](DEC-40.md) chose lambda 32 for PraNet-V2 on validation images. The paper's PraNet-V2 numbers are lambda 8. The author's framing: Polyp-PVT carries the story, PraNet-V2 supports it.
- **PolypGen:** opened with your go-ahead (31 Dec) for `PRANETV2_S3FUP_L320` only. Second FCT version of PraNet-V2 scored there; lambda was not chosen on it.
- **Comparisons** (`run_final_scores.sh`, `seed_summary.py`, six seeds, paired, 95% t interval):
  - PraNet-V2 FCT minus vanilla: PolypGen pooled (primary), five-set mean, each set.
  - FCT minus plain flips 1x, plain flips at equal cost, and three views, five-set mean, both networks.
  - FCT at lambda 32 minus lambda 8 on PraNet-V2, five sets.
  - Systematic bias and preference for upright of `PVT_FLIP3X`, `PRANETV2_FLIP3` and `PRANETV2_S3FUP_L320`; eight orientations of the last.
- **Claim:** a gain only if the interval lies above 0. All of these are reported in the paper or the records, whichever way they turn out; the paper uses lambda 32 for PraNet-V2 in either case, since the validation images chose it.
- **Status:** Applied 31 Dec: FCT ahead of vanilla on both networks; ahead of equal-cost flips in Dice on Polyp-PVT only
- **Outcome:** [EXP-38](../experiments/EXP-38.md)
- **Source:** run_final_scores.sh

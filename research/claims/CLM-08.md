---
type: claim
id: CLM-08
title: "Upside-down flips change predictions more than left-right flips"
description: "Upside-down flips change predictions more than left-right flips - recorded only in HANDOVER.md; no standalone report"
status: "recorded only in HANDOVER.md; no standalone report"
experiments: []
---

# CLM-08 Upside-down flips change predictions more than left-right flips

**Status:** recorded only in HANDOVER.md; no standalone report

**Evidence (numbers as the reports give them, Dice points):** Vanilla flip gap per direction, upside-down minus left-right: Polyp-PVT +1.66 [+0.92, +2.39] (5 seeds; seed 1 missing from the .out files), PraNet-V2 +1.88 [+0.35, +3.41] (6 seeds). Computed on 3 Dec from flip_gap.py per-direction lines in the *.out files (research/history/HANDOVER.md section 5).

**Experiments:** none (see evidence)

**Reports (the evidence):** [HANDOVER.md](../../research/history/HANDOVER.md)

**Safe version (what the paper can say):** Vanilla networks are less stable under upside-down flips than left-right ones; this fits ImageNet pretraining (left-right flips only) but does not prove it.

**Discrepancies and caveats:** Not on every test set (Polyp-PVT Kvasir and ETIS show none). After FCT the difference shrinks to +0.51 / +0.65.

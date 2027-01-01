---
type: decision
id: DEC-45
tracker_id: D45
date: 2027-01-02
description: "The paper's main comparison again, with every epoch picked on the 162 validation images; and FCT without Eq. 4, to see whether agreement alone does the work. Rules fixed before any run."
status: "Decided (you); runs pending"
---

# DEC-45 (tracker D45) Epochs picked on validation images, and FCT without Eq. 4

- **Date:** 2027-01-02
- **Why:** both mock reviews object that every epoch was picked on the five test sets, and the second that Eq. 4, which uses the label, is mixed with agreement in the ablation. The author wants the validation set to pick.
- **Runs, six seeds each, none ever scored on a test set during training** (`run_val.sh`; the flags of the paper's runs, only `--val_path` is new):
  - Polyp-PVT: FCT (`S3FUP_L80_VAL`), equal-cost flips (`PVT_FLIP3X_VAL`), FCT without Eq. 4 (`S3F_L80_VAL`; the weight of the two terms of Eq. 3 is unchanged).
  - PraNet-V2: FCT (`PRANETV2_S3FUP_L320_VAL`), equal-cost flips (`PRANETV2_FLIP3_VAL`, without the weight averaging that the earlier runs only recorded).
- **Epoch:** best Dice on the 162 validation images. Lambda stays 8 and 32: chosen on the same images ([DEC-43](DEC-43.md), [DEC-40](DEC-40.md)).
- **The test sets are opened once,** by `run_val.sh finish`, when all 30 runs are done.
- **Rules** (index, five-set mean, paired by seed, 95% t interval):
  - R1: equal-cost flips minus FCT above 0 on Polyp-PVT.
  - R2: the same on PraNet-V2.
  - R3: equal-cost flips minus FCT without Eq. 4 above 0 on Polyp-PVT. Then the paper may say that agreement alone goes below flips.
- **What follows, fixed now:**
  - These runs replace the equal-cost flips and FCT of both networks in the paper's main comparison, whatever they give. Rows that stay on the old epochs are labelled.
  - R1 not met: the paper's main claim is withdrawn or limited to the old epochs, and says so.
  - R2 not met: PraNet-V2 is reported as not confirming it.
  - R3 not met: the gain is credited to FCT as a whole, its label-guided term included, not to agreement.
- **Secondary, reported whatever they give:** official Dice of FCT against flips; Dice in the worst orientation; FCT with against without Eq. 4; the last epoch.
- **Limits, stated now:** lambda and epoch use the same 162 images. The author and I know the earlier test results of four of the five arms. PolypGen is not part of this; it needs its own go-ahead.
- **Analysis:** `_tools/val_analysis.py`, committed with this record.
- **Status:** Decided (you); runs pending
- **Source:** run_val.sh

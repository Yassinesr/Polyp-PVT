---
type: decision
id: DEC-34
tracker_id: D34
date: 2026-12-22
description: "PolypGen test of the corrected orientation index (an empty mask counts as fully unstable) as a label-free failure warning; rule fixed before any row."
status: "Applied 22 Dec: passed; the corrected index is a label-free warning of failed masks"
---

# DEC-34 (tracker D34) The corrected orientation index on PolypGen

- **Date:** 2026-12-22
- **Why:** the index missed the reliability bar of [DEC-33](DEC-33.md) on PraNet-V2 because it scores 0 when the network finds nothing in any orientation ([EXP-30](../experiments/EXP-30.md)). The correction was found on those images, so it is tested on images and checkpoints the probe has not used.
- **Corrected index:** the mean mask change under the two flips; 1 when the upright mask is empty. Label-free.
- **Data:** PolypGen single frames, six centres, 1,411 images, all with a polyp. Vanilla Polyp-PVT, PraNet-V2 and ASGNet, seeds 4-6 (seeds 1-3 were used to find the correction). Unweighted FCT of the first two, seeds 4-6. Inference only. PolypGen scored with your go-ahead.
- **Primary rule:** AUROC for Dice < 0.5, pooled over the centres, mean of the three seeds. If it is at least 0.75 on all three vanilla networks (the bar of DEC-33, unchanged), the paper may call the corrected index a label-free warning of failed masks. If not, it stays a measure of orientation bias and no further correction is tried.
- **Comparisons, reported whatever they give:** the uncorrected index; the 4-pixel shift with the same correction; mask confidence (1 - mean probability inside the mask, 1 when empty); emptiness alone. The paper may say the index warns *better* than the shift or than confidence only if the 95% interval of the AUROC difference (500 resamples of images) is above 0 on all three vanilla networks.
- **FCT, descriptive:** change in index and Dice, and Dice on the images vanilla fails (picked on one seed, scored on the others).
- **Does not test:** polyp-free frames, where a correct empty mask would be flagged; and "a lower index means a more accurate network", which stays rejected. Frames of one patient are not independent, so the intervals are too narrow.
- **Analysis:** `_tools/index_test.py`, committed with this record.
- **Status:** Applied 22 Dec: passed; the corrected index is a label-free warning of failed masks
- **Outcome:** [EXP-31](../experiments/EXP-31.md): AUROC 0.906, 0.943, 0.875. Better than the 4-pixel shift; not shown better than confidence. One image has no polyp left at 352 px, contrary to "all with a polyp" above; it changes nothing.
- **Source:** bias_probe.py (`mask_px`, `conf` added)

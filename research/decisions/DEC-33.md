---
type: decision
id: DEC-33
tracker_id: D33
date: 2026-12-22
description: "Why networks change under a flip, across networks, and whether mask change is a label-free reliability index: per-image probe, rules fixed before any data."
status: "Applied 22 Dec: index is an orientation-bias measure, not a reliability index"
---

# DEC-33 (tracker D33) Bias mechanism and the orientation index

- **Date:** 2026-12-22
- **Why:** the paper leads with the bias. Reviewers will ask why every network has it, and whether mask change under a flip (the proposed index) says anything about a network's reliability.
- **Probe:** `bias_probe.py`, one row per test image (five sets, 798 images) and checkpoint: Dice, mask change under each flip, a quarter turn and a 4-pixel shift (control), where the changed pixels lie (label boundary, unsure probabilities, missed or extra polyp) and image properties (polyp size, position, contrast, dark endoscope border). Checkpoints: vanilla Polyp-PVT, PraNet-V2, ASGNet, and the unweighted FCT of Polyp-PVT and PraNet-V2; seeds 1-3. Inference only.
- **Index (proposed name: orientation index, OI):** per image, the mean mask change under the left-right and upside-down flips; per network, its mean over images. Label-free.
- **Questions and rules, fixed before any row exists:**
  1. *Orientation, or any change?* Per network, the per-image mask change under each flip against the 4-pixel shift (paired Wilcoxon). Orientation-specific if every flip exceeds the shift on every network.
  2. *Where?* Shares of changed pixels on the label boundary (within 5 px), on unsure pixels (probability 0.2-0.8), and as missed versus extra polyp. Reported as measured.
  3. *The images or the networks?* Spearman correlation of the per-image index between each pair of vanilla networks (seed means). Above 0.5 on every pair: the same images are unstable whatever the network, so part of the cause is in the images.
  4. *Which images?* Per-image index regressed on polyp size, off-centre position, contrast and dark border, pooled over networks (standardised coefficients). Reported as measured.
  5. *Is the index a reliability signal?* Per network, Spearman(index, Dice) and the AUROC of the index for flagging failures (Dice < 0.5). The paper calls it a label-free reliability index only if the AUROC is at least 0.75 on all three vanilla networks; otherwise it is called a measure of orientation bias only.
  6. *Does FCT lower it where it matters?* Per image, the change in index and Dice from vanilla to FCT, overall and on the images vanilla failed.
- **Known limit, stated now:** across Polyp-PVT's training arms, a lower mean index does not always mean higher Dice (flip-and-rotation: 6.9%, 86.47; Spearman -0.45 over seven arms). Across networks and recipes the index measures orientation bias, not accuracy.
- **Status:** Applied 22 Dec: index is an orientation-bias measure, not a reliability index
- **Outcome:** [EXP-30](../experiments/EXP-30.md). Question 5 failed on PraNet-V2 (AUROC 0.736); 1 and 3 passed. An amended index (an empty mask counts as 1) is post hoc and needs untouched images.
- **Source:** bias_probe.py

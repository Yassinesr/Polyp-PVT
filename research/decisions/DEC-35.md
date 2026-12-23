---
type: decision
id: DEC-35
tracker_id: D35
date: 2026-12-22
description: "Causal tests of what drives the flip bias: preference or instability, systematic or random, encoder or decoder, sampling grid, and pretraining against polyp data (mirror training); rules fixed before any row."
status: "Applied 23 Dec: the polyp data set the direction (r = -0.72); most of the change is seed-specific"
---

# DEC-35 (tracker D35) What drives the flip bias: causal tests

- **Date:** 2026-12-22
- **Why:** [EXP-30](../experiments/EXP-30.md) shows that training matters and that hard images reveal the bias. It does not show where in the network the change is made, whether upright is preferred or only different, or what sets the direction. The paper should claim only what a test supports.
- **Already measured before this record (labels and pixels only, `_tools/data_orientation.py`, `evidence/runs/data_orientation.txt`):** the 1,288 training images are orientation-asymmetric. Polyps lie right of and below the centre (+0.040 [+0.032, +0.047] of the width, +0.038 [+0.029, +0.047] of the height), and the right and bottom halves are brighter. An asymmetry is not yet a cause: test 6 decides.
- **Probe:** `cause_probe.py`, five test sets, 798 images. Vanilla Polyp-PVT, PraNet-V2, ASGNet and the unweighted FCT of Polyp-PVT, seeds 1-6. Inference only.
- **Training:** `PVT_VANILLA_MIRROR`, seeds 1-3 (`run_1288.sh vanilla_mirror`): the vanilla recipe on an exact upside-down copy of the training and test images (`make_mirror_dataset.py`), checkpoint rule as vanilla but on the mirrored test sets. This equals training on the real data from ImageNet weights flipped upside-down.
- **Analysis:** `_tools/cause_analysis.py`, committed with this record. Intervals: 95%, 2,000 resamples of images, seed means.
- **Rules:**
  1. *Preference or only a difference?* Dice upright minus Dice flipped. A preference for upright is claimed if the interval is above 0 and the gap is at least 0.5 points under both flips on all three vanilla networks. If not, the paper says the networks are inconsistent, not that they favour upright.
  2. *Systematic or random?* Share of the change that repeats across retrained seeds: at least 0.5 = systematic (a bias); at most 0.25 = training randomness on hard images; between = both.
  3. *Where?* The encoder makes the bias if swapping only the encoder features gives at least 2/3 of the flip gap and the decoder alone at most 1/3, on all three networks. The reverse for the decoder. Otherwise both.
  4. *The sampling grid?* A flip moves the grid of the strided layers by at most 31 px. Shifts of 4, 16 and 31 px do that without changing orientation. The grid is ruled out as the main cause if the flip gap exceeds all three on all three networks.
  5. *Shared across networks?* Correlation of the systematic change between networks. Shared if the interval is above 0 for every pair under both flips.
  6. *Pretraining or polyp data?* Correlation r of the systematic change between vanilla and mirror-trained Polyp-PVT, upside-down flip. At most -0.5: the polyp data set the direction. At least +0.5: pretraining and architecture do. Between: both, with the data's share about (1 - r) / 2 if the two add up. The left-right flip is the control: the mirror leaves it unchanged, so r should stay positive.
- **What stays outside:** test 6 is on Polyp-PVT only. Swapped features are inputs the decoder never trained on, so shares in test 3 need not add to 1.
- **Status:** Applied 23 Dec: the polyp data set the direction (r = -0.72); most of the change is seed-specific
- **Outcome:** [EXP-32](../experiments/EXP-32.md). Passed: 4, 6. By the rules: 2 = random, 3 = both. Failed: 1 and 5, each only through ASGNet's left-right flip, which it trains on.
- **Source:** cause_probe.py, make_mirror_dataset.py, run_1288.sh (`vanilla_mirror`)

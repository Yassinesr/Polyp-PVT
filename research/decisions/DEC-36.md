---
type: decision
id: DEC-36
tracker_id: D36
date: 2026-12-23
description: "Is the polyp's own shading the cue behind the upside-down bias? In-place edits on trained networks and training on opposite light; rules fixed before any row."
status: "Applied 24 Dec: the polyp carries the bias (74-84%); its linear shading is not the cause"
---

# DEC-36 (tracker D36) The cue: does the polyp's shading carry the flip bias?

- **Date:** 2026-12-23
- **Why:** [EXP-32](../experiments/EXP-32.md) shows that the polyp training data set the direction of the upside-down bias, but not through which cue. Polyp position and image brightness do not explain it.
- **Lead (exploratory, seen before this record; `_tools/polyp_shading.py`, `evidence/runs/polyp_shading.txt`):**
  - 70% of the training polyps are brighter toward the bottom (slope +0.047 of log brightness per SD of height); left-right they are balanced (51%).
  - The polyp's appearance alone points the same way in the four test sets where mirror training reversed the bias (72-100% of images read as upright), and not in ETIS (43%), the one set where it did not.
  - Background and dark frame point the wrong way in ColonDB and CVC-300 (0-39%), where the networks still prefer upright.
  - The preference for upright rises with the slope on all three vanilla networks, also within test sets (rho +0.12 to +0.16), reverses in the mirror-trained network (-0.17) and is absent in FCT (-0.01).
- **Hypothesis:** networks learn the usual direction of light on a polyp. Flipping the image reverses it, and a bump lit from the wrong side reads as something else.
- **Probe:** `cue_probe.py`, five test sets, inference only. Vanilla Polyp-PVT, PraNet-V2, ASGNet, the unweighted FCT of Polyp-PVT (seeds 1-6) and the mirror-trained Polyp-PVT (1-3). Each image is edited with its label: only the polyp flipped in place, or only the polyp's linear brightness ramp reversed. With the whole-image flips, the preference splits exactly into two parts and the cost of the editing cancels.
- **Training:** `PVT_VANILLA_LITLOW` and `PVT_VANILLA_LITHIGH`, seeds 1-3, vanilla recipe. Training images identical except that every polyp's vertical ramp is raised (+0.15, lit more from below) or lowered (-0.15, lit more from above). Same edit size and soft edge in both arms; real, unedited test sets for checkpoints and scoring.
- **Rules** (`_tools/cue_analysis.py`, committed with this record; 95% intervals, 2,000 resamples of images, seed means):
  1. *Where in the image?* The polyp carries the upside-down bias if its share of the preference is at least 2/3 on all three vanilla networks; the surroundings if at most 1/3 on all three; otherwise both.
  2. *Is shading a cause in trained networks?* Yes if Dice with the polyp lit from below minus lit from above (upright shape and flipped shape averaged) is above 0 on all three vanilla networks and below 0 on the mirror-trained one. It is the *main* cause only if shading also makes at least half of the preference on all three.
  3. *Does the light in the training data set the direction?* Yes if the preference for upright on real images is higher after LITLOW than after LITHIGH. If LITHIGH itself prefers upside-down (interval below 0), the light's direction alone is enough to reverse the bias.
  4. *Left-right control (descriptive):* training polyps have no left-right light direction, so the left-right shading effect should be near 0.
  5. *FCT (descriptive):* its lit-below minus lit-above effect against vanilla's.
- **If it fails:** the paper says the cue is unknown, as now. No further cue is tried without a new record.
- **Limits, stated now:** only the linear part of the shading is edited; highlights, texture and outline stay. The edit uses the label and leaves a soft edge about 4% of the image wide. Training test on one network.
- **Status:** Applied 24 Dec: the polyp carries the bias (74-84%); its linear shading is not the cause
- **Outcome:** [EXP-33](../experiments/EXP-33.md). Rule 1 passed (polyp). Rules 2 and 3 failed (shading). The opposite-light networks learned the edit as a shortcut.
- **Source:** cue_probe.py, make_lit_dataset.py, run_1288.sh (`vanilla_litlow`, `vanilla_lithigh`)

---
type: decision
id: DEC-38
tracker_id: D38
date: 2026-12-26
description: "Do plain flips remove the systematic flip bias as well as FCT? Inference on existing checkpoints of both networks; rules and what each outcome means for the paper fixed before any plain-flips row."
status: "Applied 26 Dec: not settled on both networks; plain flips remove about as much of the bias as FCT"
---

# DEC-38 (tracker D38) Plain flips against FCT on the systematic bias

- **Date:** 2026-12-26
- **Why:** the paper offers FCT as the fix for the bias. On Dice, plain flip augmentation comes close or level outside Polyp-PVT's five sets ([CLM-06](../claims/CLM-06.md), [CLM-07](../claims/CLM-07.md)). FCT's own ground is the bias itself, and plain flips were never measured on it.
- **Known before this record:** the index (mean mask change) is lower for FCT than for plain flips, 6.3% against 8.0% on Polyp-PVT and 9.8% against 11.4% on PraNet-V2. FCT leaves 21-26% of Polyp-PVT's systematic change ([EXP-32](../experiments/EXP-32.md)). No systematic change or preference has been measured for plain flips, for the three views, or for any flip-trained PraNet-V2.
- **Probe:** `cause_probe.py`, five test sets, 798 images, seeds 1-6, best five-set epoch, inference only. Arms: `PVT_FLIP1` (plain flips), `S3` (three supervised views, no consistency), `PRANETV2_FLIP1`, `PRANETV2_S3`, `PRANETV2_S3FUP_L80` (FCT). Vanilla and Polyp-PVT's FCT are taken from EXP-32.
- **Primary measure:** systematic change = the part of the mask change that repeats across the six seeds, mean of both flips, as a share of the mask.
- **Rules** (`_tools/flips_analysis.py`; 95% intervals, 4,000 resamples of images), per network:
  - *FCT removes clearly more:* plain flips minus FCT is above 0 and FCT leaves at most 0.67 of what plain flips leave.
  - *FCT removes more, by a small margin:* above 0, but FCT leaves more than 0.67.
  - *As well as each other:* the interval includes 0 and the ratio's interval lies within 0.80-1.25.
  - *Plain flips remove more:* below 0.
  - *Not settled:* anything else.
- **Secondary, reported whatever they give:** preference for upright over upside-down and the index, FCT against plain flips, paired by seed; FCT against the three views, which shows what the consistency adds to the bias.
- **What it means for the paper, fixed now:**
  - Clearly more on both networks: FCT is presented as the fix for the bias, and that comparison goes into the paper.
  - Clearly more on Polyp-PVT only: the claim is limited to Polyp-PVT, and PraNet-V2's result is stated.
  - Small margin, level, not settled, or worse on Polyp-PVT: the paper leads with the bias and its cause, flip training is the remedy, and FCT is its strongest version at most.
- **Limits, stated now:** intervals resample images, not seeds; frames of one video are not independent. FCT costs about 3.3 times plain flips' training.
- **Status:** Applied 26 Dec: not settled on both networks; plain flips remove about as much of the bias as FCT
- **Outcome:** [EXP-35](../experiments/EXP-35.md). The paper leads with the bias and its cause; flip training is the remedy; FCT is its strongest version at most.
- **Framing superseded:** 31 Dec, by [DEC-44](DEC-44.md). The measurements and the limit on the bias claim stand.
- **Source:** cause_probe.py, _tools/flips_analysis.py

---
type: decision
id: DEC-28
tracker_id: D28
date: 2026-12-14
description: "WDNet (MICCAI 2025) is the third network: six seeds, vanilla vs FCT, reported whatever the outcome."
status: "To confirm (you)"
---

# DEC-28 (tracker D28) WDNet is the third network, pre-registered

- **Date:** 2026-12-14
- **Decision:** WDNet (MICCAI 2025, github.com/hedongdong6060/WDNet at 7edc0dd) is the third network. It is a wavelet-input CNN trained from scratch: a different family from Polyp-PVT and PraNet-V2, with no pretrained encoder, and its recipe uses no flips. It is chosen before any WDNet run. No other third network is trained to replace it.
- **Runs:** `WDNET_VANILLA_s1..s6` and `WDNET_S3LMUP_s1..s6` (`run_1288.sh wdnet_vanilla | wdnet_s3lmup`). Both arms use its loss (two-class cross-entropy) and recipe: AdamW 6e-5, weight decay 0.05, batch 8, 50 epochs, one scale, its per-step warmup and cosine schedule, no clipping. FCT is S3LMUP, as on the other two networks. The checkpoint is the best five-set epoch, evaluated every epoch, as for every network in the paper.
- **Reported:** paired five-set Dice, FCT minus vanilla, mean over the six seeds and the number of seeds won, with ETIS and PolypGen as for the other networks. Reported in the paper whatever the outcome.
- **Fixed before seed 1:** the memory setting, chosen with smoke runs of the FCT arm (20 steps plus the five-set evaluation, on a 12 GB GPU): `WDNET_AMP=1`, `WDNET_ACCUM=1`, the whole batch of 8 in one pass (peak 9,229 MiB allocated; parts of 4 peaked at 8,253 MiB). Batch norm sees all 8 images, as in its train.py. Used for all 12 runs.
- **Descriptive, not a gate:** the vanilla seed-1 flip gap (mask change under a flip). WDNet has no pretrained weights, so the random-weight controls (EXP-20) predict a small inherited orientation bias.
- **Differences from its own code, disclosed in the paper:**
  - Its loader's wavelet transform runs inside the model, on the 352 x 352 image, so a flipped view is the transform of the flipped image.
  - Its decoder's feature noise is flipped with the view in FCT's flipped passes and in `flip_gap.py`, and drawn from a fixed seed at evaluation. The upright forward is unchanged.
  - Mixed precision, where its train.py is full precision.
  - The checkpoint rule above replaces its pick on the test sets' IoU every 5 epochs.
- **Status:** To confirm (you)
- **Source:** hosts.py (WDNetHost), run_1288.sh

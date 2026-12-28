---
type: decision
id: DEC-39
tracker_id: D39
date: 2026-12-26
description: "Does the preference for upright follow the share of upside-down training images? Training on 25, 50 and 75% mixes, Polyp-PVT and PraNet-V2; rules fixed before any mixed run."
status: "Applied 28 Dec: dose response on both networks"
---

# DEC-39 (tracker D39) Mixed-orientation training: a dose response for the cause

- **Date:** 2026-12-26
- **Why:** mirror training reverses the preference on two networks ([EXP-32](../experiments/EXP-32.md), [EXP-34](../experiments/EXP-34.md)). That compares two extremes. If the training data set the bias, the shares in between should give preferences in between.
- **Known before this record:** the two ends. Preference for upright (Dice upright minus upside-down, points), best epoch: Polyp-PVT +3.41 at 0% and -2.29 at 100%; PraNet-V2 +3.28 and -2.02. Plain flips, which show every image both ways, leave +0.34 and +1.30 ([EXP-35](../experiments/EXP-35.md)). No network has been trained on a fixed mix.
- **Training:** the vanilla recipes on 25, 50 and 75% upside-down images (`run_1288.sh vanilla_mix`, `pranetv2_mix`). Each image keeps one orientation for the whole run. Which images are turned is drawn per seed, with the same share in Kvasir and ClinicDB (`make_mix_dataset.py`). Polyp-PVT seeds 1-3; PraNet-V2 seeds 1-6, because its preference varies about twice as much between seeds.
- **Checkpoint:** best five-set epoch on test sets mixed in the same share, as the two ends were picked on upright and on upside-down test sets. This choice could create a trend by itself, so the last epoch, which nobody picks, must show it too.
- **Probe:** `mix_probe.py` on the real, upright test sets, 798 images, best and last epoch.
- **Primary measure:** change in preference from 25% to 75% (line through the three mixes). Only the new runs enter it, since the ends are known.
- **Rules** (`_tools/mix_analysis.py`), per network. "Falls" means that the 95% interval over images and the 95% interval over runs are both below 0.
  - *Dose response:* falls at the best and at the last epoch; the means are ordered 25% > 50% > 75%; all three lie between the two ends.
  - *Follows the mix, shape not settled:* falls at both epochs, but the order or the range fails.
  - *Not claimed:* falls at the best epoch only.
  - *Not shown:* otherwise. *Contradicted:* rises, with both intervals above 0.
- **Shape, not a rule:** a straight line is not required. Seeing some images of each orientation may remove most of the preference, which would give steep ends and a flat middle. The distance from the straight line is reported.
- **What it means for the paper, fixed now:**
  - Dose response on both networks: the graph goes into the cause section as the main proof.
  - On one network: the graph shows both, and the claim names the one.
  - Not shown on either: the mirror result stands for the extremes, and the paper says that the share between them was tested and showed no trend.
  - Contradicted on either: the claim that the training data set the bias is reopened before any text is written.
- **Secondary, reported whatever they give:** the index and the upright Dice at each share.
- **Limits, stated now:** ClinicDB's frames come from few videos, so near-identical frames can appear in both orientations. Three seeds per share on Polyp-PVT. One flip.
- **Status:** Applied 28 Dec: dose response on both networks
- **Outcome:** [EXP-36](../experiments/EXP-36.md). All rules met; the graph goes into the cause section as the main proof.
- **Source:** make_mix_dataset.py, run_mix.sh, mix_probe.py, _tools/mix_analysis.py

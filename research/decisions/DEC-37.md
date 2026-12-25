---
type: decision
id: DEC-37
tracker_id: D37
date: 2026-12-24
description: "Last step of the cause search: which property of the polyp (light, detail, rim, outline) carries the upside-down bias, and mirror training on PraNet-V2; rules fixed before any row."
status: "Applied 25 Dec: second mirror passed (r = -0.61); no single property; cue search closed"
---

# DEC-37 (tracker D37) Which property of the polyp, and a second mirror experiment

- **Date:** 2026-12-24
- **Why:** [EXP-33](../experiments/EXP-33.md) places the bias in the polyp and rules out its linear shading. Curved shading, colour, texture, highlights, rim and outline were not separated. The mirror proof ([EXP-32](../experiments/EXP-32.md)) covers one network.
- **Lead (exploratory, seen before this record):** a linear classifier reads up from down best in the polyp's smooth shading and colour (72-73% of training polyps), less in rim (65%), detail (64%) and outline (59%). Only shading, colour and rim relate to the polyp-carried preference within test sets, on PraNet-V2 and ASGNet, not on Polyp-PVT.
- **Probe:** `part_probe.py`, five test sets, inference only. Vanilla Polyp-PVT, PraNet-V2, ASGNet, FCT on Polyp-PVT (seeds 1-6), mirror-trained Polyp-PVT and PraNet-V2 (1-3). One ingredient is turned in place at a time: **light** (smooth brightness and colour, curved shading included), **detail** (texture, vessels, highlights), **rim** (band outside the polyp), all three, or the whole polyp. The outline's part is the whole polyp minus the three.
- **Control:** every edit is also made left-right, which damages the image alike but keeps up and down. Part = [preference after the left-right edit - preference after the upside-down edit] / 2. Pure damage scores 0. (In EXP-33's split pure damage would have scored half; its polyp result was rechecked and stands.)
- **Training:** `PRANETV2_VANILLA_MIRROR`, seeds 1-3 (`run_1288.sh pranetv2_mirror`), as EXP-32's mirror arm.
- **Rules** (`_tools/part_analysis.py`, `_tools/cause_analysis.py`; 95% intervals, 2,000 resamples of images):
  1. *Contributor:* the ingredient's part is above 0 on all three vanilla networks and below 0 on mirror-trained Polyp-PVT.
  2. *Main property:* a contributor whose share of the whole polyp's part is at least 0.5 on all three.
  3. If none is a main property, the paper says that the networks use a combination of the polyp's appearance, and names the contributors.
  4. *Second mirror:* as DEC-35 rule 6. r of the systematic upside-down change, vanilla against mirror-trained PraNet-V2: at most -0.5, the data set the direction there too; at least +0.5, they do not; between, both.
- **Stop rule:** the cue search ends here, whatever this gives.
- **Limits, stated now:** ingredients are separated by a blur of 0.15 x the square root of the polyp's area; light and detail depend on that choice. The outline is a remainder and includes interactions. Edits use the label and fade out at the outline.
- **Status:** Applied 25 Dec: second mirror passed (r = -0.61); no single property; cue search closed
- **Outcome:** [EXP-34](../experiments/EXP-34.md). Rule 4 passed. Rules 1 and 2: no property qualifies, so rule 3 applies: a combination, which differs by network.
- **Source:** part_probe.py, run_1288.sh (`pranetv2_mirror`)

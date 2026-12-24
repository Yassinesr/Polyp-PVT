# Which cue carries the flip bias: the polyp yes, its linear shading no

[DEC-36](../decisions/DEC-36.md): rules and analysis committed (f35585b04) before any row. Five test sets, 798 images, seeds 1-6 (mirror and opposite-light networks: 1-3). Rows: `evidence/tables/cue.tsv` (`cue_probe.py`). Output: `evidence/runs/cue_analysis.txt` (`_tools/cue_analysis.py`). Exploratory lead: `evidence/runs/polyp_shading.txt`. Probe Dice at 352 px, averages over images, 95% intervals over images.

## Verdict

"The polyp itself carries the upside-down bias: flipping only the polyp in place accounts for 84% (ASGNet), 74% (PraNet-V2) and 75% (Polyp-PVT) of the preference for upright, and the surroundings for the rest. The direction of light on the polyp is not the cause: reversing its linear brightness ramp accounts for 6-13%, and the registered effect is not above 0 on Polyp-PVT or ASGNet. Training on polyps lit from opposite sides did not change the preference on real images (-0.14 [-3.06, +2.84] points). Which property of the polyp's appearance the networks use is unknown."

## Registered tests, upside-down flip (Dice points)

```
                     preference            in the polyp          surroundings          polyp share   lit below - above     shading share
Polyp-PVT            +3.41 [+2.67,+4.18]   +2.55 [+2.01,+3.10]   +0.86 [+0.43,+1.33]   0.75          +0.14 [-0.12,+0.40]   0.08
PraNet-V2            +3.28 [+2.33,+4.27]   +2.43 [+1.69,+3.22]   +0.85 [+0.35,+1.40]   0.74          +0.94 [+0.61,+1.30]   0.13
ASGNet               +2.70 [+2.00,+3.38]   +2.28 [+1.86,+2.73]   +0.43 [-0.01,+0.87]   0.84          +0.16 [-0.07,+0.39]   0.06
Polyp-PVT mirror     -2.28 [-3.16,-1.44]   -2.61 [-3.27,-1.98]   +0.33 [-0.22,+0.86]   1.14          -1.23 [-1.58,-0.93]   0.41
Polyp-PVT FCT        +0.99 [+0.62,+1.40]   +0.51 [+0.25,+0.76]   +0.48 [+0.21,+0.78]   0.51          -0.12 [-0.31,+0.07]   -0.17
```

1. **Where: the polyp.** Share at least 2/3 on all three vanilla networks: passed. The mirror-trained network's preference is also in the polyp, with the sign reversed. FCT brings the polyp's part from 2.55 to 0.51 points.
2. **Shading in trained networks: failed.** Above 0 only on PraNet-V2; below 0 on the mirror-trained network, as predicted. It is a small contributor at most.
3. **Light in the training data: failed.** LITLOW and LITHIGH prefer upright equally on real images (+4.75, +4.89).
4. **Left-right control:** the preference is again mostly in the polyp (0.80 and 0.83 on the two networks that have one); shading effects are at most 0.3 points on the vanilla networks.
5. **FCT:** no shading effect (-0.12 [-0.31, +0.07]).

## Post hoc check (24 Dec): the polyp result is not editing damage

The split into parts has a weakness: an edit that only damages the image, so that upright and flipped score alike, would show a share of 0.5. Damage cannot *reverse* a preference, so that is the stricter test. After turning only the polyp upside-down in place, Dice upright minus flipped is -1.69 [-2.41, -0.96] (Polyp-PVT), -1.57 [-2.43, -0.68] (PraNet-V2), -1.85 [-2.39, -1.29] (ASGNet), +2.94 [+2.16, +3.82] (mirror-trained) and -0.02 [-0.40, +0.35] (FCT). The preference follows the polyp against the rest of the image. Damage pulls a share toward 0.5, so 0.74-0.84 is if anything too low.

## The training test is weak evidence either way

The opposite-light networks learned the edit as a shortcut: their best five-set Dice on real images is 0.58-0.63, against 0.86-0.87 for vanilla. Their response to the edited ramp is huge and in the trained direction (lit below minus above +29.3 for LITLOW, -25.1 for LITHIGH). So a network *can* learn light direction when it marks the polyp reliably, but these networks do not represent vanilla training. The case against shading rests on test 2.

## What this does to the lead

The per-image link between shading and preference (rho +0.11 to +0.21, reversed by mirror training) is real but not causal: shading goes along with another property of the polyp's appearance.

## Limits

- "Polyp" means the polyp's box flipped in place with a soft edge of about 4% of the image: outline, texture, highlights, and the rim where it meets the bowel wall all move together.
- The polyp stays where it is, so its position counts as surroundings here.
- Only the linear part of the shading was reversed. Highlights and curved shading were not tested apart.
- The edits use the label.

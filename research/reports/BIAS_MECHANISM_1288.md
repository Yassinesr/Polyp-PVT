# Why networks change under a flip, and what the index measures

`bias_probe.py` ([DEC-33](../decisions/DEC-33.md), rules fixed before any row): one row per image (five test sets, 798 images) and checkpoint, seeds 1-3. Vanilla Polyp-PVT (PVTv2), PraNet-V2 (Res2Net CNN), ASGNet (PVTv2); unweighted FCT of the first two. Rows: `evidence/tables/bias_probe.tsv`, `evidence/tables/bias_probe_fct.tsv`. Every number below: `_tools/bias_analysis.py`, output in `evidence/runs/bias_analysis.txt`. Averages here are over all 798 images, not over the five sets, so they differ from the paper's five-set means. Dice is the probe's own at 352 px, not the official evaluator's.

## Verdict

"Networks are only as stable as the orientations their training shows them, and the instability surfaces on hard images: the same images are unstable in a CNN and in transformers, and one network's index predicts another network's failures (Polyp-PVT's index on PraNet-V2's failures: AUROC 0.88). On a typical image the change is a small edge wobble; most changed pixels come from a tenth of the images, where whole regions appear or vanish. Polyp size, position, contrast and the dark border explain at most 13% of it. As registered, the index fails the reliability rule (PraNet-V2 AUROC 0.736, below 0.75), because it cannot see an image on which the network finds nothing in every orientation."

## The six registered questions

1. **Orientation, or any change? Orientation-specific by the registered rule.** Every flip changes masks more than a 4-pixel shift on every network (p < 1e-82).
```
mask change (%)     left-right  upside-down  quarter turn  4-px shift  flip / shift
Polyp-PVT vanilla      13.8        16.0         16.1          6.9       2.0x, 2.3x
PraNet-V2 vanilla      18.4        20.2         22.9          7.3       2.5x, 2.8x
ASGNet vanilla          8.3        13.8         14.1          4.6       1.8x, 3.0x
```
   Limit: a 4-pixel shift is a small change, and 4 is the stride of the first PVTv2 stage, so it is a mild control. It shows that part of the change (the shift alone gives 33-55% as much) is general fragility, not that the rest scales with orientation alone.
2. **Where? A small edge wobble on a typical image; whole regions on a few.** Pooled over images, only 21-22% of all changed pixels lie within 5 px of the label's boundary, and only 7-15% are pixels the upright view was unsure about (probability 0.2-0.8). A tenth of the images hold 56-60% of the changed pixels. On a typical image the change is small (median 700-1,000 of 123,904 pixels) and at the edge (mean per-image boundary share 57-65%). Extra polyp slightly outweighs missed polyp (58-61% outside the label).
3. **The images or the networks? The images, in large part.** Per-image index (seed means), Spearman: Polyp-PVT and ASGNet 0.90, Polyp-PVT and PraNet-V2 0.74, PraNet-V2 and ASGNet 0.70; all above the registered 0.5, and unchanged given polyp size (0.88, 0.73, 0.70). Post hoc, one seed against one seed: 0.82, 0.58, 0.55 across networks, against 0.87, 0.61 and 0.85 between seeds of Polyp-PVT, PraNet-V2 and ASGNet. Polyp-PVT and ASGNet share a backbone family; the CNN pairs are the independent evidence.
4. **Which images? Smaller polyps, weakly.** Pooled standardised coefficients: size -0.24, off-centre +0.11, contrast -0.02, dark border -0.04; R2 0.08 (0.05-0.13 per network). Simple image properties do not explain the instability. Difficulty does: the index falls as Dice rises (Spearman -0.78, -0.58, -0.79).
5. **A reliability signal? Not as registered.** AUROC for flagging Dice < 0.5: Polyp-PVT 0.941, ASGNet 0.933, PraNet-V2 **0.736** (seeds 0.676, 0.688, 0.846). The rule asked for 0.75 on all three, so the paper calls the index a measure of orientation bias only.
6. **Does FCT lower it where it matters? Yes.** The index falls on 94% (Polyp-PVT, 14.9 to 8.7) and 83% (PraNet-V2, 19.3 to 13.6) of images. The shift control falls much less (6.9 to 5.5, 7.3 to 6.8). The raw gains on images vanilla failed (+8.8 and +14.1 Dice) are inflated by selection: see C.

## Post hoc checks (not registered)

- **B. Why the rule fails.** PraNet-V2 predicts nothing, in every orientation, on 40, 36 and 11 images (seeds 1-3); two empty masks agree, so the index is 0 on a complete miss. All but 1-2 of its unflagged failures are these. Without them its AUROC is 0.938, 0.943, 0.929; counting an empty mask as index 1, 0.955, 0.958, 0.936 (other arms 0.925-0.957). This amended definition was found on these images and needs a test on images not used here before the paper may claim it. It is also only right where a polyp is known to be present: all 798 images here contain one, so an empty mask is a miss by construction, while on a polyp-free frame it would flag a correct output. PolypGen as prepared holds no polyp-free frames either (`prep_polypgen.py`).
- **A shift does nearly as well on transformers.** The 4-pixel shift alone reaches AUROC 0.931 (Polyp-PVT) and 0.896 (ASGNet), but 0.579 on PraNet-V2. So failure warning comes mostly from general instability; it is not special to flips.
- **C. FCT's gain without selection bias.** Images picked on one vanilla seed, both arms scored on the other two: on failures +3.5 Dice (Polyp-PVT) and +6.2 (PraNet-V2), against +0.19 and +2.30 on the rest. On the most unstable quarter +1.01 and +5.47, against 0.26-0.38 and 1.83-2.26 on the other three.

- **D. Hard images, without shared masks.** The index and Dice of one checkpoint share its upright mask, so the test is repeated across networks and seeds: the index of one network (seed s) against the Dice of another (seed t). Polyp-PVT's index flags PraNet-V2's failures with AUROC 0.882 (rho -0.70) and ASGNet's with 0.907; ASGNet's index flags PraNet-V2's with 0.874. PraNet-V2's index is weaker everywhere (0.72), for the reason in B.

## What causes it: the evidence together

- **Networks are stable under what training shows them.** Intervention, same network and data (Polyp-PVT, six seeds, five-set means): no flips 12.5%, plain flips at the same cost 8.0%, three flipped views 7.8%, FCT 6.25%. Showing the flips does most of the work; the consistency adds the rest. Across recipes the same holds: ASGNet trains on left-right flips and changes 6.4% under them, 11.6-11.9% under the other orientations ([EXP-28](../experiments/EXP-28.md)); FCT lowers the trained flips by 33-53% and the untrained quarter turns by 19-24% ([EXP-29](../experiments/EXP-29.md)).
- **The starting asymmetry differs by backbone.** ImageNet pretraining creates it in Polyp-PVT; PraNet-V2 has as much with random weights ([EXP-20](../experiments/EXP-20.md)). It is not one shared source.
- **Hard images reveal it** (questions 2-4, check D): whichever the network, the changes fall on the images that networks get wrong.

## Limits

- "Hard" means "networks get it wrong"; there is no independent difficulty label. Check D removes the shared mask, not the shared training set.
- Across training recipes a lower index does not mean higher Dice (Spearman -0.45 over seven Polyp-PVT arms; flip and rotation 6.9% and 86.47).
- The probe did not record the flipped view's probability, so "not near the threshold" is known for the upright view only.

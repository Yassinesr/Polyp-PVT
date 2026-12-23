# What drives the flip bias: causal tests

[DEC-35](../decisions/DEC-35.md): rules and analysis committed (c448c1571) before any row. Five test sets, 798 images, seeds 1-6 (mirror-trained: 1-3). Rows: `evidence/tables/cause.tsv`, `evidence/tables/cause_pairs.tsv`. Outputs: `evidence/runs/cause_analysis.txt` (`_tools/cause_analysis.py`), `evidence/runs/cause_followup.txt` (`_tools/cause_followup.py`, post hoc). Averages over all 798 images, probe Dice at 352 px. Intervals: 95% over images.

## Verdict

"The polyp training data set the direction of the upside-down bias: retraining Polyp-PVT on an upside-down copy of the data reverses it (r = -0.72 [-0.79, -0.65]; vanilla is 3.4 Dice points better upright, the mirror-trained network 2.3 points better upside-down). The sampling grid is not the main cause, and the encoder alone is enough to produce the change. But only 4-22% of the mask change repeats from seed to seed: most of it is instability on hard images that differs with every retraining, so the index measures orientation sensitivity, of which the systematic bias is a part."

## The six registered tests

1. **Preference: all three networks prefer upright to upside-down; the full rule fails on ASGNet's left-right flip.** Dice upright minus flipped:
```
                       left-right               upside-down
Polyp-PVT              +1.30 [+0.65, +2.00]     +3.42 [+2.70, +4.16]
PraNet-V2              +1.04 [+0.22, +1.84]     +3.28 [+2.29, +4.20]
ASGNet                 +0.05 [-0.27, +0.38]     +2.71 [+2.03, +3.43]    (trains on left-right flips)
Polyp-PVT mirror       +0.18 [-0.54, +0.94]     -2.29 [-3.14, -1.49]
Polyp-PVT FCT          +0.15 [-0.23, +0.55]     +0.99 [+0.60, +1.37]
```
   The one exception is the network that trains on that flip. Per set, upside-down: ClinicDB 7-8 points on every vanilla network, ETIS and Kvasir 0-4. The mirror reverses it on four sets, not on ETIS (+1.2).
2. **Systematic or random: random by the rule.** Share of the change repeated across seeds: Polyp-PVT 0.18 (h), 0.20 (v); PraNet-V2 0.11, 0.13; ASGNet 0.04, 0.22; all at most 0.25. The flip gap is about as large as the gap between two retrained seeds (Polyp-PVT 13.9 and 15.7 against 12.2; PraNet-V2 18.2 and 19.7 against 20.3; ASGNet 8.4 and 13.8 against 11.5).
3. **Where: "both" by the rule; the encoder is sufficient everywhere.** Encoder features alone give 105-134% of the flip gap; the decoder alone 30% (ASGNet), 46% (PraNet-V2), 80% (Polyp-PVT). Stage 1 contributes almost nothing in the two networks that read it (0.01, 0.07); stages 2-4 carry it. Shares above 1 are possible because swapped features are inputs the decoder never saw.
4. **Sampling grid: ruled out as the main cause.** The flip gap exceeds shifts of 4, 16 and 31 px on every network; it is about twice the largest shift gap (14.8 against 6.9; 18.9 against 9.3; 11.1 against 5.7).
5. **Shared across networks: the upside-down change is, the left-right change is not.** Upside-down r = 0.54 (Polyp-PVT, ASGNet), 0.44 (Polyp-PVT, PraNet-V2), 0.33 (PraNet-V2, ASGNet), all intervals above 0. Left-right: 0.37 for the two networks without flips, 0.00 for both pairs with ASGNet. The registered rule (every pair, both flips) fails.
6. **Pretraining or polyp data: the data.** r = -0.72 [-0.79, -0.65], rule at most -0.5. If the two sources add, the data's share is about 86%. Control: left-right r = +0.36 [+0.27, +0.45], positive as expected. The other networks agree without being retrained: the mirror's upside-down change is also opposite to ASGNet's (-0.52) and PraNet-V2's (-0.31).

## Post hoc

- **FCT on Polyp-PVT removes most of the systematic part:** left after FCT 26% [21, 33] (left-right) and 21% [16, 26] (upside-down). Of the seed-specific part, 67% [63, 72] and 63% [59, 67] is left, so FCT acts mostly on the bias. The preference for upright falls by 1.15 [0.50, 1.81] and 2.43 [1.69, 3.17] points.
- **Which cue in the data is unknown.** Training polyps lie low and right and the images are brighter there, but neither the polyp's position nor the brightness asymmetry of a test image predicts its preference consistently across networks, and neither does on Polyp-PVT, where the reversal was shown.

## How this fits the earlier results

- [EXP-20](../experiments/EXP-20.md): the *feature* asymmetry of Polyp-PVT is in the ImageNet weights. That is a different quantity: features can be asymmetric while the direction of the *mask* error is set by the polyp data. The paper must not call the mask bias "inherited from pretraining".
- [EXP-30](../experiments/EXP-30.md): the changes fall on hard images. Test 2 says why the index tracks failure: most of it is instability.

## Limits

- The mirror experiment is on Polyp-PVT, three seeds, upside-down flip only.
- Each arm's checkpoint was picked on test sets in its own orientation, which can enlarge a preference in either direction.
- "Systematic" means repeated across seeds that share data and pretraining.
- Frames of one video are not independent; intervals are too narrow.

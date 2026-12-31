# Final scores for the consistency-led paper

[DEC-41](../decisions/DEC-41.md): comparisons fixed (3eb4d4fbb) before scoring. No training. Official evaluator (`seed_summary.py`), six seeds, paired, 95% t interval; outputs in `evidence/runs/final_five_*.txt` and `final_polypgen_*.txt`. Bias: `evidence/runs/final_bias.txt` (`_tools/final_bias.py`), 798 images, 95% over images.

## Verdict

"PraNet-V2's FCT at lambda 32 beats vanilla on PolypGen (+2.26 [0.86, 3.65], 5/6) and on the five sets (+2.17 [0.90, 3.44], 6/6). Against flips at equal cost, FCT's five-set Dice is higher on Polyp-PVT (+0.50 [0.02, 0.99], 5/6) and not shown on PraNet-V2 (+0.22 [-0.53, 0.97])."

## Dice (points)

```
FCT minus                    Polyp-PVT (lambda 8)            PraNet-V2 (lambda 32)
vanilla, PolypGen pooled     +0.62 [+0.20, +1.04] 6/6 *      +2.26 [+0.86, +3.65] 5/6
vanilla, five sets           +0.57 [+0.20, +0.95] 5/6        +2.17 [+0.90, +3.44] 6/6
plain flips 1x, five sets    +0.54 [+0.08, +0.99] 6/6        +0.61 [+0.01, +1.21] 5/6
plain flips 3x, five sets    +0.50 [+0.02, +0.99] 5/6        +0.22 [-0.53, +0.97] 5/6
three views, five sets       +0.21 [-0.34, +0.76] 5/6        +0.67 [-0.20, +1.54] 5/6
FCT at lambda 8, five sets   -                               +0.21 [-0.98, +1.41] 4/6
```
*from [POLYPGEN_UNWEIGHTED_1288](POLYPGEN_UNWEIGHTED_1288.md).

PraNet-V2 against vanilla at lambda 8 was +2.50 on PolypGen (6/6) and +1.96 on the five sets. The paper uses lambda 32, chosen on validation images, whichever is higher.

## Which part of the mask change is left (share of vanilla's)

```
                        systematic bias      instability          upright minus upside-down
Polyp-PVT  flips 1x     0.25 [0.21, 0.30]    0.80 [0.77, 0.84]    +0.34 [-0.11, +0.80]
           flips 3x     0.21 [0.16, 0.28]    0.82 [0.78, 0.85]    +0.55 [+0.07, +1.04]
           three views  0.33 [0.28, 0.39]    0.80 [0.76, 0.84]    +1.13 [+0.65, +1.63]
           FCT          0.23 [0.19, 0.28]    0.65 [0.61, 0.68]    +0.99 [+0.60, +1.38]
PraNet-V2  flips 1x     0.23 [0.18, 0.29]    0.79 [0.75, 0.84]    +1.30 [+0.77, +1.85]
           flips 3x     0.39 [0.32, 0.48]    0.68 [0.64, 0.72]    +0.83 [+0.26, +1.37]
           three views  0.41 [0.34, 0.50]    0.72 [0.67, 0.76]    +1.32 [+0.70, +1.94]
           FCT, l 32    0.20 [0.15, 0.26]    0.68 [0.63, 0.72]    +0.62 [+0.17, +1.07]
```

- **The two networks differ.** At equal cost, FCT's lead over flips is in the instability on Polyp-PVT (2.06 [1.60, 2.53] of the mask; bias level) and in the bias on PraNet-V2 (0.49 [0.30, 0.69]; instability level). "FCT's advantage lies in the instability" holds for Polyp-PVT only.
- **Eight orientations, PraNet-V2, seeds 1-3:** FCT lowers the change by 43% and 51% under the flips, 48% under the half turn, and 13-22% under quarter turns and transposes.

## Post hoc, 31 Dec: Dice at the last epoch

`_tools/last_epoch_dice.py`, output `evidence/runs/last_epoch_dice.txt`. Asked for by a mock review: no test image selects the last epoch. Values are the training-time evaluation in the logs, not the official evaluator. Lambda 8 on Polyp-PVT was still chosen on the five test sets.

```
FCT minus            Polyp-PVT                  PraNet-V2 (lambda 32)
vanilla              +1.02 [+0.35, +1.69] 6/6   +5.96 [+4.09, +7.83] 6/6
plain flips 1x       +0.94 [+0.47, +1.42] 6/6   +4.12 [+2.22, +6.02] 6/6
plain flips 3x       +0.98 [-0.30, +2.26] 5/6   +6.08 [+0.69, +11.47] 6/6
three views          +1.15 [+0.20, +2.09] 6/6   +6.81 [+4.23, +9.38] 6/6
```

- On Polyp-PVT the lead over equal-cost flips is not shown at the last epoch. The mean of the last ten epochs, computed at the same time, gives +1.16 [+0.01, +2.31]; the last epoch is the one to report.
- PraNet-V2's other arms fall by 5 to 7 points from their best to their last epoch, so its large gaps there measure late-training stability as much as accuracy.

## Post hoc, 31 Dec: epochs picked on Kvasir and ClinicDB only

`indomain_pick.py --compare`, output `evidence/runs/final_indomain_pick.txt`. The rule dates from 2 Dec ([INDOMAIN_PICK_1288](INDOMAIN_PICK_1288.md)); it is applied here to the paper's FCT. The epoch comes from the two in-domain sets, so ColonDB, CVC-300 and ETIS play no part in it. Training-time scores, not the official evaluator.

```
FCT minus, mean of the three unseen sets   Polyp-PVT                   PraNet-V2 (lambda 32)
vanilla                                    +0.61 [-0.14, +1.36] 5/6    +3.51 [-0.05, +7.07] 5/6
plain flips 1x                             +0.89 [+0.14, +1.63] 5/6    +1.52 [-0.28, +3.31] 5/6
plain flips 3x                             +1.54 [+0.32, +2.77] 5/6    +1.39 [-3.19, +5.98] 4/6
three views                                +1.12 [-0.36, +2.59] 4/6    +0.86 [-0.63, +2.35] 4/6
```

- Polyp-PVT's lead over equal-cost flips holds on sets that did not choose the epoch. They did take part in choosing lambda 8 ([DEC-43](../decisions/DEC-43.md)).
- Under this rule no gain over vanilla is shown on either network's unseen mean.
- Picking on the five-set mean, the last epoch and the mean of the last ten are in the same file; all four are to be reported together.

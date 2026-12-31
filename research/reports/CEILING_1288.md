# Can more flips replace consistency? Part 1: equal training cost

[DEC-40](../decisions/DEC-40.md): rules, choice of lambda and analysis committed (43933e3ed) before any run. Rows: `evidence/tables/ceiling.tsv` (best and last epoch, per image), `evidence/tables/ceiling_val.tsv` (validation images). Output: `evidence/runs/ceiling_analysis.txt` (`_tools/ceiling_analysis.py`). Six seeds, paired; index and Dice are means of the five test sets.

## Verdict

"At FCT's training cost, plain flips stop short of FCT's orientation index on both networks: by 1.63 points [0.96, 2.30] on Polyp-PVT (6/6 seeds) and by 1.19 [0.39, 2.00] on PraNet-V2 (6/6), where FCT's strength was chosen on held-out validation images (lambda 32). FCT's Dice is not lower on either. Three times the flips barely move Polyp-PVT's index (8.03 to 7.88)."

## Results (best five-set epoch)

```
                              index    above FCT, over seeds      Dice     FCT ahead by
Polyp-PVT  plain flips 1x      8.03    +1.78 [+1.23, +2.32] 6/6   86.81    +0.61 [+0.15, +1.06]
           three views         7.79    +1.54 [+0.79, +2.29] 6/6   87.16    +0.26 [-0.32, +0.84]
           plain flips 3x      7.88    +1.63 [+0.96, +2.30] 6/6   86.85    +0.57 [+0.08, +1.05]
           FCT, lambda 8       6.25                               87.42
PraNet-V2  plain flips 1x     11.42    +2.85 [+1.82, +3.88] 6/6   82.34    +0.55 [-0.24, +1.34]
           three views        10.08    +1.50 [+0.54, +2.47] 5/6   82.10    +0.79 [-0.32, +1.90]
           plain flips 3x      9.77    +1.19 [+0.39, +2.00] 6/6   82.67    +0.22 [-0.82, +1.27]
           FCT, lambda 8       9.84    +1.26 [+0.35, +2.18] 5/6   82.78    +0.12 [-1.16, +1.40]
           FCT, lambda 32      8.57                               82.89
```

Probe Dice (352 px), not the official evaluator, so slightly above the paper's values.

- **Rule check at the last epoch:** plain flips 3x stay above FCT on average on both networks, as the rule asks: +1.63 [+0.84, +2.43] on Polyp-PVT, +1.44 [-2.22, +5.10] on PraNet-V2, where single runs vary widely and the interval includes 0.
- **Choice of lambda on PraNet-V2** (162 validation images, seeds 1-3): lambda 8, 16, 32 give index 4.50, 3.73, 2.89 and Dice 90.20, 90.75, 91.15. The rule picks 32, the strongest tried; a still stronger pull was not tried.
- **Same three views with and without the pull:** -1.54 and -1.50 points, so showing the views in parallel is not what lowers the index.
- **Dice:** ahead of equal-cost flips on Polyp-PVT (+0.57 [+0.08, +1.05]); not shown on PraNet-V2.

## Limits

- Lambda was chosen on validation images for PraNet-V2, but on the five test sets for Polyp-PVT (lambda 8, by Dice).
- PraNet-V2's FCT in earlier reports is lambda 8. Its PolypGen Dice, systematic bias and eight-orientation numbers have not been measured at lambda 32.
- The index covers the two flips that FCT and plain flips train on, not rotation.
- The claim covers equal cost only. Part 2 (six times the training) was dropped before any run.

## Post hoc, 31 Dec: Dice in the worst orientation

`_tools/worst_view.py`, output `evidence/runs/worst_view.txt`. Not registered; computed after the results above, to test whether a lower index buys accuracy, since FCT is trained on the agreement that the index measures. Dice (352 px) of each image in the worst of its three orientations, five-set mean, paired by seed.

```
                     worst view    FCT ahead by
Polyp-PVT  flips 1x      83.67     +0.92 [+0.27, +1.57]
           flips 3x      83.64     +0.95 [+0.22, +1.68]
           three views   83.53     +1.06 [+0.21, +1.91]
           FCT           84.59
PraNet-V2  flips 1x      77.24     +2.28 [+1.25, +3.32]
           flips 3x      78.65     +0.88 [-0.11, +1.87]   not shown
           three views   77.62     +1.91 [+0.58, +3.23]
           FCT, l 32     79.53
```

Polyps lost (Dice below 0.5) in at least one orientation: fewer with FCT on average, but against equal-cost flips the interval includes 0 on both networks. Not claimed.

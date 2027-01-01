# Flips against FCT at unseen hospitals: same Dice, steadier masks on Polyp-PVT

[DEC-42](../decisions/DEC-42.md): rules and analysis committed (cdfa2015c) before any row. PolypGen, 1,411 images, six centres, seeds 1-6, best five-set epoch, no training. Rows: `evidence/tables/polypgen_index.tsv`; outputs `evidence/runs/polypgen_flips.txt` (`_tools/polypgen_flips.py`) and `evidence/runs/final_polypgen_*.txt` (official evaluator). Intervals: 95% t over six seeds, paired.

## Verdict

"At unseen hospitals, FCT's masks are steadier than those of flips at equal training cost on Polyp-PVT: 1.36 index points [0.75, 1.98], 6/6, and 1.41 [0.77, 2.04] with empty masks counted as unstable. On PraNet-V2 the lead is 2.06 [1.31, 2.81], 6/6, but 1.82 [-0.68, 4.31] with that check, so by the rule no claim is made. Dice is level on both networks."

## Orientation index on PolypGen (%)

```
                         index   minus FCT               empty = 1   minus FCT
Polyp-PVT  no flips      12.16   +4.64 [+4.02, +5.26]    12.21       +4.59 [+3.93, +5.25]
           flips 1x       8.93   +1.41 [+0.73, +2.08]     9.07       +1.45 [+0.63, +2.26]
           flips 3x       8.89   +1.36 [+0.75, +1.98]     9.03       +1.41 [+0.77, +2.04]
           three views    8.81   +1.28 [+0.54, +2.02]     8.87       +1.25 [+0.48, +2.02]
           FCT, l 8       7.52                            7.62
PraNet-V2  no flips      17.60   +7.83 [+6.77, +8.88]    20.63       +7.58 [+5.65, +9.50]
           flips 1x      12.89   +3.11 [+2.07, +4.16]    15.06       +2.01 [+0.66, +3.36]
           flips 3x      11.83   +2.06 [+1.31, +2.81]    14.87       +1.82 [-0.68, +4.31]
           three views   11.69   +1.92 [+1.17, +2.66]    15.13       +2.07 [+0.47, +3.67]
           FCT, l 32      9.77                           13.06
```

FCT is steadier than equal-cost flips on 84% (Polyp-PVT) and 78% (PraNet-V2) of the images.

## Dice, pooled, FCT minus (points)

```
                     Polyp-PVT                   PraNet-V2
flips 1x             -0.12 [-0.77, +0.52] 2/6    +0.47 [-0.39, +1.33] 4/6
flips 3x             -0.10 [-0.60, +0.40] 2/6     0.00 [-1.01, +1.01] 4/6
worst view, 352 px:
no flips             +2.80 [+2.36, +3.24] 6/6    +6.49 [+5.23, +7.74] 6/6
flips 3x             +0.59 [-0.05, +1.23] 5/6    +1.26 [-0.06, +2.58] 5/6
```

## Reading

- The pattern of the five test sets repeats: three times the flips (8.9%) or three views (8.8%) leave Polyp-PVT where flips left it (8.9%); comparing the views goes further (7.5%).
- The worst-view lead over equal-cost flips, shown on Polyp-PVT's five sets, is not shown here.
- PraNet-V2 finds nothing on some images, and how often varies between seeds; that is what widens its check.
- If [DEC-43](../decisions/DEC-43.md) picks another lambda for Polyp-PVT, its FCT rows are measured again.

## Post hoc, 1 Jan 2027: how much it depends on one hospital or a few images

`_tools/polypgen_robust.py`, output `evidence/runs/polypgen_robust.txt`. Index, equal-cost flips minus FCT, points. Not planned in DEC-42.

```
             Polyp-PVT                     PraNet-V2
C1  n=251    +1.45 [+1.07, +1.84] 6/6      +1.84 [+1.36, +2.31] 6/6
C2  n=270    +0.90 [-0.02, +1.83] 5/6      +2.17 [+0.95, +3.38] 6/6
C3  n=455    +0.91 [+0.27, +1.55] 6/6      +1.82 [+0.70, +2.94] 6/6
C4  n=146    +1.39 [-0.09, +2.86] 5/6      +1.77 [-1.64, +5.18] 3/6
C5  n=206    +2.67 [+0.84, +4.50] 6/6      +2.89 [+1.27, +4.51] 5/6
C6  n=83     +1.74 [+0.64, +2.84] 6/6      +2.17 [+0.81, +3.53] 6/6
```

- Polyp-PVT: the lead is in the same direction at every hospital, shown at four of six, and 1.14 to 1.58 with any one hospital left out. Resampling images and seeds together: +1.36 [+0.79, +1.94].
- The typical image improves less than the mean: median +0.55. Trimming 5% at both ends leaves +1.21; dropping only the 5% of images that favour FCT most leaves +0.50.
- Frames of one patient are not independent, and no grouping by patient was used, so every interval over images is somewhat too narrow.
- Only the best epoch was scored on PolypGen.

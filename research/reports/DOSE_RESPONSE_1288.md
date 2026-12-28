# Mixed-orientation training: the bias follows the share of upside-down training images

[DEC-39](../decisions/DEC-39.md): rules, analysis and probe committed (b86e026c1) before any mixed run. Polyp-PVT seeds 1-3 and PraNet-V2 seeds 1-6 at 25, 50 and 75% upside-down images; probe on the real test sets, 798 images, best and last epoch. Rows: `evidence/tables/mix.tsv`. Output: `evidence/runs/mix_analysis.txt` (`_tools/mix_analysis.py`). Figure: `_tools/fig_dose.py`.

## Verdict

"Dose response on both networks: from 25% to 75% upside-down training images the preference for upright falls by 2.44 Dice points on Polyp-PVT (95% over images 1.57 to 3.34, over runs 0.37 to 4.50) and by 2.31 on PraNet-V2 (1.43 to 3.25, 0.91 to 3.70), in order, between the two ends, at the best and at the last epoch. With half of the images turned, no preference is shown on either network."

## Preference for upright (Dice upright minus upside-down, points; 95% over images)

```
share upside-down     0%                     25%                    50%                    75%                    100%
best epoch
  Polyp-PVT           +3.41 [+2.68, +4.18]   +0.70 [+0.07, +1.35]   -0.25 [-0.79, +0.29]   -1.73 [-2.35, -1.12]   -2.28 [-3.13, -1.42]
  PraNet-V2           +3.28 [+2.35, +4.26]   +0.90 [+0.25, +1.60]   -0.30 [-0.88, +0.28]   -1.41 [-2.01, -0.81]   -2.02 [-2.95, -1.10]
last epoch
  Polyp-PVT           +3.16 [+2.36, +3.95]   +0.83 [+0.21, +1.48]   +0.24 [-0.33, +0.81]   -1.53 [-2.18, -0.88]   -2.73 [-3.70, -1.77]
  PraNet-V2           +4.21 [+3.12, +5.32]   +1.79 [+1.01, +2.56]   -0.64 [-1.35, +0.07]   -0.73 [-1.48, -0.02]   -3.80 [-5.11, -2.51]
```

- **Rules, all met on both networks:** falls over images and over runs at the best epoch; the same at the last epoch, which nobody picked (2.36 [0.53, 4.19] and 2.51 [1.06, 3.97] over runs); means ordered; all three mixes between the ends.
- **Shape:** not a straight line. At the best epoch the three mixes lie 0.7 to 1.3 points below the line between the ends: the first quarter of turned images removes the most.
- **Index and Dice (secondary):** the index at the best epoch is lowest for a mix (13.4% at 25% on Polyp-PVT, 16.8% at 50% on PraNet-V2) but stays far above plain flips' 10.4% and 14.5% on the same scale. A fixed mix removes the preference, not the instability. Upright Dice falls on Polyp-PVT as fewer upright images are left (83.1, 82.2, 81.6, 81.2, 80.3).

## Checks

- All 27 runs finished (99 and 29 evaluations); 45 runs with both epochs, 798 images each.
- The 18 old runs give the rows recorded in EXP-32 and EXP-34 exactly.
- The first PraNet-V2 run at 50% was started again after its data folder was rebuilt by the other queue while it was reading (e7392eb2e). It had saved nothing.

## Limits

- Single seeds vary by about a point; one or two per share sit on the other side of zero at 25 and 50%.
- ClinicDB's frames come from few videos, so near-identical frames can appear in both orientations.
- One flip, two networks.

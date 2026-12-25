# Plain flips against FCT on the systematic flip bias

[DEC-38](../decisions/DEC-38.md): rules and analysis committed (432936100) before any plain-flips row. Five test sets, 798 images, seeds 1-6, inference on existing checkpoints. Rows: `evidence/tables/cause_flips.tsv`, `evidence/tables/cause_pairs_flips.tsv`; vanilla and Polyp-PVT's FCT from EXP-32. Outputs: `evidence/runs/flips_analysis.txt` (`_tools/flips_analysis.py`), `evidence/runs/flips_followup.txt` (`_tools/flips_followup.py`, post hoc). Intervals: 95% over images unless seeds are named.

## Verdict

"Plain flip augmentation removes about three quarters of the systematic flip bias on both networks (75% on Polyp-PVT, 77% on PraNet-V2), and FCT is not shown to remove more (77% and 79%; FCT / plain flips 0.93 [0.77, 1.11] and 0.92 [0.67, 1.26]): by the rule, not settled. FCT's index is lower on every seed of both networks because it also removes more of the instability that differs from seed to seed."

## Results

```
                      systematic change     left of vanilla       seed-specific left    upright - upside-down   index*
Polyp-PVT vanilla     2.88 [2.53, 3.26]     1.00                  1.00                  +3.41 [+2.68, +4.18]    14.8
  plain flips (1x)    0.72 [0.60, 0.85]     0.25 [0.21, 0.30]     0.80 [0.77, 0.84]     +0.34 [-0.11, +0.80]    10.4
  three views (3x)    0.95 [0.81, 1.09]     0.33 [0.28, 0.39]     0.80 [0.76, 0.84]     +1.13 [+0.65, +1.63]    10.1
  FCT (3.3x)          0.67 [0.56, 0.78]     0.23 [0.19, 0.28]     0.65 [0.61, 0.68]     +0.99 [+0.60, +1.38]     8.4
PraNet-V2 vanilla     2.63 [2.31, 2.99]     1.00                  1.00                  +3.28 [+2.31, +4.22]    18.9
  plain flips (1x)    0.60 [0.48, 0.74]     0.23 [0.18, 0.29]     0.79 [0.75, 0.84]     +1.30 [+0.77, +1.85]    14.5
  three views (3x)    1.09 [0.89, 1.30]     0.41 [0.34, 0.50]     0.72 [0.67, 0.76]     +1.32 [+0.70, +1.94]    13.1
  FCT (3.3x)          0.55 [0.43, 0.69]     0.21 [0.16, 0.27]     0.70 [0.66, 0.74]     +0.95 [+0.48, +1.45]    13.1
```
*mean over all 798 images, so higher than the paper's five-set means.

- **Rule (plain flips minus FCT, systematic change):** +0.05 [-0.07, +0.18] and +0.05 [-0.13, +0.22] of the mask. "Not settled" on both: the interval includes 0 and the ratio's interval is wider than 0.80-1.25. In size the two are level.
- **Preference for upright:** plain flips leave less than FCT on Polyp-PVT (-0.65 [-1.07, -0.22] over images; -0.65 [-1.53, +0.24] over seeds, 1/6); no difference shown on PraNet-V2.
- **Index:** lower for FCT on every seed, by 1.97 [1.17, 2.78] and 1.40 [0.47, 2.33] points over seeds, 6/6 on both.
- **What the consistency adds over the three views:** less systematic change on both networks (FCT / three views 0.70 [0.59, 0.84] and 0.51 [0.39, 0.66]).

## Post hoc: where FCT's lower index comes from

FCT leaves 0.81 [0.76, 0.85] and 0.88 [0.83, 0.94] of the seed-specific change that plain flips leave. Its retrained seeds also agree more on the upright image: 10.7% against 11.9% (Polyp-PVT) and 17.5% against 18.8% (PraNet-V2), both differences above 0. Against the three views this holds on Polyp-PVT only; on PraNet-V2 the three views' seeds agree more than FCT's.

## What it means for the paper (fixed in DEC-38)

"Not settled on Polyp-PVT" means that the paper leads with the bias and its cause, flip training is the remedy, and FCT is its strongest version at most. It must not say that FCT removes the bias better than plain flips. It may say that FCT lowers the index further, on every seed of both networks, by reducing the instability.

## Limits

- Intervals resample images, not seeds; frames of one video are not independent.
- FCT trains at about 3.3 times the cost of plain flips. No plain-flips arm at that cost was probed here.
- The three views show each image in all orientations every step; plain flips show one at random.

## Post hoc, 26 Dec: what FCT gives beyond plain flips

`_tools/fct_vs_flips_summary.py`, output `evidence/runs/fct_vs_flips_summary.txt`. Not registered. The registered FCT-against-flips tests used the earlier FCT and were not met ([CLM-06](../claims/CLM-06.md)).

- **Polyp-PVT, official five-set Dice, seeds paired:** FCT - plain flips +0.53 [+0.08, +0.98], 6/6. Plain flips gain on ETIS (+1.73 [+1.14, +2.33], 6/6) and lose on average on ClinicDB, ColonDB and CVC-300 (-0.28, -0.63, -0.83, each interval includes 0), so their mean does not move (+0.04). FCT gains about as much on ETIS (+1.59) and does not lose elsewhere.
- **Hard images** (the quarter with the highest vanilla index, picked on one seed and scored on the others), index: Polyp-PVT vanilla 39.5, plain flips 28.5, FCT 24.0 (FCT - plain -4.56 [-7.12, -1.99], lower on 6/6 seeds); PraNet-V2 42.4, 32.9, 30.4 (-2.59 [-4.67, -0.51], 6/6). Dice there: +2.15 [-0.56, +4.87] and +0.77 [-2.53, +4.07], not shown.
- **Training images:** plain flips already bring the index to 1.2% (Polyp-PVT) and 3.0% (PraNet-V2), FCT to 0.8% and 2.1%. The difference that matters appears on unseen images.
- **Equal cost:** none of this separates FCT from plain flips trained three times as long on PraNet-V2 (index 9.8% both; Dice +0.04 [-1.20, +1.28]).

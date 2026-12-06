# Plain flips and eight orientations at the stock cost, PraNet-V2 (4 Dec 2026)

- **Runs** (six seeds each, `run_pranetv2_orient.sh` on one GPU, 3–4 Dec; merged from branch `pranetv2-orient`, a50f67d2d):
  - PRANETV2_FLIP1: standard flip augmentation. One ordinary batch of 8 per step; each image upright, left-right or upside-down at random.
  - PRANETV2_ROT8: each image turned to one of the eight exact symmetries of the square (flips and quarter turns, no interpolation).
- **Checks:**
  - All 12 runs finished with 29 evaluations each, at 161 batches per epoch (vanilla's).
  - Orientations came out in equal shares. FLIP1 seed 1 drew 37,533 / 37,112 / 37,411, which is 1,288 × 29 × 3.
  - The three pre-registered numbers below, recomputed from the raw logs, match the summary (`evidence/runs/pranetv2_orient_summary.txt`).

## Pre-registered results (rules fixed on 3 Dec in `run_pranetv2_orient.sh`, before any run)

| Step | Comparison | Five-set mean, last 10 evaluations | Verdict |
|---|---|---|---|
| 1, primary | FLIP1 − vanilla | **+3.01 [+2.33, +3.69], 6/6** | **Met: flips help at no extra cost** |
| 1, secondary | FLIP1 − FLIP3 (stock vs three times the compute per step) | +0.57 [−0.66, +1.81], 4/6 | No compute effect shown |
| 2, primary | ROT8 − FLIP1 | +0.44 [−0.62, +1.50], 4/6 | No difference shown at six seeds |

**Secondary rules** (reported whatever they show).

FLIP1 − vanilla:
- unseen mean (ColonDB, CVC-300, ETIS), last 10 evaluations: +4.40 [+3.56, +5.25], 6/6;
- epoch picked on Kvasir + ClinicDB: five-set +1.45 [−0.72, +3.62], unseen +1.99 [−1.42, +5.41], 5/6;
- best five-set epoch ("oracle"), official eval_dice: +1.56 [+0.66, +2.46], 6/6, with ETIS +4.42 [+1.18, +7.65], 6/6;
- last evaluation: +1.84 [−0.27, +3.95], 5/6.

ROT8 − FLIP1:
- unseen mean, last 10 evaluations: +0.35 [−1.08, +1.78];
- epoch picked on Kvasir + ClinicDB: +0.10 [−1.74, +1.94];
- oracle, official: −0.24 [−0.90, +0.42], 1/6;
- last evaluation: +0.31 [−3.43, +4.05].

ROT8 − vanilla: last 10 evaluations +3.45 [+2.11, +4.80], 6/6; unseen +4.75 [+3.09, +6.41].

**Flip gap** (test mean, oracle checkpoints):

| Arm | Flip gap |
|---|---|
| Vanilla | 15.59% |
| FLIP1 | 11.42% |
| ROT8 | 10.65% |
| FLIP3 | 9.77% |
| Views alone | 10.08% |
| FCT | 10.25% |

## Not planned in advance: the earlier arms against plain flips (logged scores)

| Comparison | Last 10 evaluations | Oracle |
|---|---|---|
| FCT (S3LMUP) − FLIP1, five-set | −0.60 [−1.58, +0.39], 1/6 | +0.17 [−0.83, +1.18], 3/6 |
| Views alone (S3E) − FLIP1, five-set | **−1.65 [−2.02, −1.28], 0/6** | −0.04 [−0.85, +0.78], 3/6 |
| Views alone (S3E) − FLIP1, unseen mean | −2.95 [−3.57, −2.34], 0/6 | −0.36 [−1.39, +0.67], 2/6 |

## Reading

- **Standard flip augmentation, at the vanilla cost per step, gives PraNet-V2 its whole gain:** +3.01 over the last 10 evaluations (6/6) and +4.40 on the unseen sets. Three times the compute per step adds nothing shown.
  - **Much of this gap is vanilla's decline late in training** under the constant learning rate. From its best epoch to its last 10 evaluations, vanilla's logged five-set mean falls 5.4 points; the flip arms fall 3.3–4.0.
  - **The gain is smaller where the rule yields a checkpoint someone could use, and not significant at six seeds:** +1.45 [−0.72, +3.62] with the epoch picked on Kvasir + ClinicDB, and +1.84 [−0.27, +3.95] at the last evaluation.
  - **What would settle it:** more seeds, or a validation split carved from the training images.
- **Quarter turns on top of the flips add nothing shown at six seeds.**
- **With FLIP_CONTROL_1288.md:** on PraNet-V2, nothing tested improves on plain flip augmentation. That covers FCT, the three supervised views, random flips at three times the compute, and eight orientations.
- **The views do worse at the end of training.** At their best epoch they match plain flips, but over the last 10 evaluations they fall 1.65 points behind it on every seed. This was not planned and is reported as an observation only: the views also take three times the effective batch per step, and random flips at that batch (FLIP3) are −0.57 against FLIP1.

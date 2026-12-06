# Plain flips on Polyp-PVT, and FCT against them (5 Dec 2026)

- **Runs:** PVT_FLIP1, six seeds, from `run_pvt_flips.sh`.
  - The Polyp-PVT vanilla recipe, with each training image turned at random to upright, left-right or upside-down.
  - Trained on the server on 4–5 Dec; merged from branch `pvt-flips` (3952fcefe).
  - Seed 1's queue stopped after its training finished, when the script was replaced while running. Its checkpoint was then scored by hand, and seeds 2 and 3 were rerun on both GPUs.
- **Checks:**
  - All six runs finished with 99 evaluations each, at 81 batches per epoch (vanilla's).
  - Orientations came out in equal shares (seed 1: 127,506 / 127,334 / 127,696, which is 1,288 × 99 × 3).
  - Both tests below, recomputed from the raw logs, match `evidence/runs/pvt_flips_summary.txt`.

## Pre-registered results

Five-set mean, averaged over the last 10 evaluations, seeds 1–6 paired.

| Test | Result | Verdict |
|---|---|---|
| Plain flips − vanilla (rule fixed 4 Dec, before any run) | +0.03 [−0.64, +0.69], 4/6 | No difference shown |
| FCT (S3LMUP) − plain flips (fixed 4 Dec, after launch, before any run finished) | +0.40 [−0.22, +1.02], 4/6 | No difference shown at six seeds |

**Secondary rules** (reported whatever they show).

Plain flips − vanilla:
- picked on Kvasir + ClinicDB: −0.09 [−0.64, +0.46];
- oracle, official eval_dice: +0.04 [−0.49, +0.57];
- last evaluation: +0.08 [−0.44, +0.60];
- unseen mean, last 10 evaluations: +0.07 [−0.96, +1.11].

FCT − plain flips:

| Rule | Five-set mean | Unseen mean |
|---|---|---|
| Picked on Kvasir + ClinicDB | +0.26 [−0.37, +0.89], 3/6 | +0.31 [−0.80, +1.43] |
| Oracle, official eval_dice | +0.48 [−0.00, +0.97], p 0.051, 5/6 | +0.52 [−0.25, +1.30] (logged) |
| Last 10 evaluations | +0.40 [−0.22, +1.02], 4/6 | +0.18 [−0.89, +1.26] |
| Last evaluation | +0.48 [−0.25, +1.20], 5/6 | +0.11 [−1.34, +1.56] |

**Not a test:** views alone (S3) − plain flips is +0.56 [−0.72, +1.85] over the last 10 evaluations and +0.33 [−0.26, +0.92] at the oracle pick.

**Flip gap** (test mean, oracle checkpoints):

| Arm | Flip gap |
|---|---|
| Vanilla | 12.47% |
| Plain flips | 8.03% |
| Views alone | 7.79% |
| FCT | 7.47% |

## Reading

- **On Polyp-PVT, plain flip augmentation does not change Dice under any rule,** although it lowers the flip gap from 12.5% to 8.0%.
  - On PraNet-V2 it gave the whole gain (ORIENT_1288.md), so the two networks differ.
- **FCT leans above plain flips on Polyp-PVT under every rule (+0.26 to +0.48), but no interval clears zero at six seeds.**
  - The pre-registered test therefore gives no FCT claim on Polyp-PVT's five test sets.
  - Over the last 10 evaluations, the paired spread (SD about 0.59) implies that about 17 seeds would be needed to detect +0.40 with 80% power. At the oracle pick (SD about 0.47), about 8 seeds would be needed for +0.48.
- **Polyp-PVT is the one network where FCT may do more than flips. It is not shown yet.**

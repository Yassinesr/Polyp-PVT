# Flips-only control on PraNet-V2: random flips match the views and FCT (3 Dec 2026)

- **Runs:**
  - PRANETV2_FLIP3, the control: per optimizer step, three passes of 8 *different* images, each turned at random to upright, left-right or upside-down.
  - PRANETV2_S3E, views alone trained afresh with the same code.
  - Both have six seeds, from `run_pranetv2_flipcontrol.sh`, trained on the server on 2–3 Dec.
  - Logs, summary (`evidence/runs/pranetv2_flipcontrol_summary.txt`) and flip-gap rows merged from branch `pranetv2-flipcontrol` (6c3a51665).
- **Checks:**
  - All 12 runs finished with 29 evaluations each.
  - The control ran 54 loader batches of 24 per epoch for 87 epochs.
  - It drew the three orientations in equal shares (seed 1: 112,254 / 111,820 / 112,094, which is 1,288 × 87 × 3).
  - The primary below, recomputed from the raw logs, matches the summary.

## Pre-registered result (rule fixed on 2 Dec in `run_pranetv2_flipcontrol.sh`, before any run)

**Primary: views alone − control, five-set mean, mean of the last 10 evaluations: −1.08 [−2.32, +0.16], p 0.076, views ahead in 1 of 6 seeds.**

- Under the rule, this means no difference is shown at six seeds.
- From the interval's upper end, the views are at most about 0.16 points better than random flips.

Secondary rules, reported whatever they show (views alone − control):

| Rule | Five-set mean | Unseen mean (ColonDB, CVC-300, ETIS) |
|---|---|---|
| Last 10 evaluations | −1.08 [−2.32, +0.16], 1/6 | −1.76 [−3.41, −0.12], 1/6 |
| Picked on Kvasir + ClinicDB | −1.16 [−1.87, −0.46], 1/6 | −1.88 [−3.48, −0.28], 1/6 |
| Best five-set epoch ("oracle"), official eval_dice | −0.48 [−1.55, +0.59], 2/6 | −0.45 [−2.74, +1.84], 2/6 (logged) |
| Last evaluation | +0.81 [−5.48, +7.10], 2/6 | +0.30 [−7.24, +7.83], 2/6 |

The secondary rules lean toward random flips.

**Weight averaging (rule: EMA − raw, same primary rule; helps if the interval is above 0).**
- Views +0.85 [−0.06, +1.75], 5/6.
- Control −0.38 [−2.02, +1.26], 3/6.
- Not shown.
- Exploratory only: with the epoch picked on Kvasir + ClinicDB, EMA − raw is +2.54 [+1.11, +3.98] (6/6) for the views and +0.20 [−1.09, +1.49] for the control.

**Drift check:** old views alone (30 Nov) − fresh views alone, last 10 evaluations, is +0.04 [−0.83, +0.91]; oracle +0.05 [−0.85, +0.94]. The code changes left the views unchanged.

## Not planned in advance: FCT and vanilla against random flips

Computed with `indomain_pick.py --compare` from the logged scores.

| Comparison | Last 10 evaluations | Oracle |
|---|---|---|
| FCT (S3LMUP) − random flips, five-set | −0.03 [−1.04, +0.99], 3/6 | −0.16 [−1.18, +0.87], 3/6 |
| Random flips − vanilla, five-set | **+2.44 [+1.31, +3.56], 6/6** | +1.86 [+0.82, +2.89], 6/6 (official eval_dice +1.95 [+0.94, +2.95]) |
| Random flips − vanilla, unseen mean | **+3.21 [+1.57, +4.85], 6/6** | +2.28 [+0.74, +3.83], 6/6 |

**Flip gap** (test mean, oracle checkpoints):

| Arm | Flip gap |
|---|---|
| Vanilla | 15.59% |
| Views alone | 10.08% (fresh: 10.24%) |
| FCT | 10.25% |
| Random flips | 9.77% |

## Reading

- **On PraNet-V2, random flips at the same compute per step reproduce the gain of the views and of FCT over vanilla.**
  - Showing all three flips of an image in one step adds nothing measurable.
  - The consistency term adds nothing on top (PRANETV2_VIEWS_1288.md).
  - Random flips make the masks just as flip-consistent.
- **"Regular flip augmentation isn't enough" and "FCT beats flip augmentation" cannot be claimed on PraNet-V2.**
- **Remaining confound:** the control takes three passes of 8 images per optimizer step, three times a standard step. Standard flip augmentation, one pass per step, is the next arm (`run_pranetv2_orient.sh`), together with eight exact orientations.
- **Polyp-PVT has no flips-only control yet.** Its +0.48 over the rotation-and-flip baseline (FLIP_BASELINE_1288.md) more likely reflects the rotations than any advantage of the views.

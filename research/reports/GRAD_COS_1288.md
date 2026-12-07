# Gradient similarity of the flipped views: the cross-view sharpness step is dropped (2 Dec 2026)

`grad_cos_check.py`, run on the server on 2 Dec. Its decision rule was fixed in the script's header before the run.

## What was measured

- **Networks:** the six PraNet-V2 views-alone runs (PRANETV2_S3).
  - "init": as built, before training.
  - "final": each run's `last.pth`.
- **Data:** 16 pairs of training batches (8 images at 352 × 352).
- **For each pair, the gradient of the supervised loss** for:
  - the upright batch;
  - the batch flipped left-right;
  - the batch flipped upside-down;
  - a different upright batch.
- **The quantity:** r = (cos(upright, flip) − cos(upright, other batch)) / (1 − cos(upright, other batch)).
  - r = 0: a flipped copy's gradient is no more alike than another batch's. That is the regime where a sharpness-aware ascent from different samples has failed in published work.
  - r = 1: same-batch SAM.

## Rule (fixed before the run)

The sharpness step gets a training screen only if the median r over the six seeds is at least 0.5 at both stages.

## Result: DROP

| Stage | cos(upright, flip) | cos(upright, other batch) | r per seed | Median r |
|---|---|---|---|---|
| init | 0.048–0.066 | 0.031–0.061 | −0.004 to +0.023 | +0.010 |
| final | 0.179–0.276 | 0.069–0.147 | +0.118 to +0.177 | +0.141 |

- **At the start of training,** a flipped copy's gradient is as unrelated to the upright gradient as another batch's.
- **By the end,** flipped copies are more alike than other batches on every seed, but r stays far below 0.5. The nudged step would sit close to different-batch SAM.
- **No training run is spent on it.** This check is its reported outcome.

**Side note, not a test.** To the network, a flipped copy acts almost like a new batch, at least early in training. That fits the views working as batch augmentation. The flips-only control (`run_pranetv2_flipcontrol.sh`) tests what follows from it directly.

## Output, as pasted

```
host pranetv2 | views arm PRANETV2_S3 | 16 pairs of batches of 8 at 352 | seeds 1 2 3 4 5 6 | device cuda
  init  seed 1  cos up-h +0.024  up-v +0.074  flip +0.049  other batch +0.034  r +0.015
  init  seed 2  cos up-h +0.046  up-v +0.050  flip +0.048  other batch +0.042  r +0.006
  init  seed 3  cos up-h +0.046  up-v +0.062  flip +0.054  other batch +0.031  r +0.023
  init  seed 4  cos up-h +0.031  up-v +0.067  flip +0.049  other batch +0.048  r +0.001
  init  seed 5  cos up-h +0.064  up-v +0.068  flip +0.066  other batch +0.053  r +0.014
  init  seed 6  cos up-h +0.065  up-v +0.050  flip +0.058  other batch +0.061  r -0.004
  final seed 1  cos up-h +0.171  up-v +0.188  flip +0.179  other batch +0.069  r +0.118
  final seed 2  cos up-h +0.270  up-v +0.258  flip +0.264  other batch +0.134  r +0.150
  final seed 3  cos up-h +0.214  up-v +0.230  flip +0.222  other batch +0.114  r +0.122
  final seed 4  cos up-h +0.160  up-v +0.246  flip +0.203  other batch +0.083  r +0.131
  final seed 5  cos up-h +0.261  up-v +0.291  flip +0.276  other batch +0.147  r +0.151
  final seed 6  cos up-h +0.249  up-v +0.258  flip +0.253  other batch +0.092  r +0.177

  init  median r over 6 seeds: +0.010  (rule: >= 0.5)
  final median r over 6 seeds: +0.141  (rule: >= 0.5)
VERDICT: DROP the sharpness step without a training run
```

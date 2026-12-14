---
type: object
cluster: evaluation
universe: live
status: verified 2026-12-06
entity: eval_dice.py
description: How a run becomes a number - maps, official Dice, paired statistics, the four epoch-picking rules, flip gap.
---

# Evaluation and statistics

A run's checkpoint becomes prediction maps (`Test_maps.py` -> `result_map/<run>/`), the maps become official meanDic (`eval_dice.py`), and paired arms become an interval (`seed_summary.py`: paired t 95% interval, exact permutation p, seeds won). Log-based rules use the scores the training script printed (`indomain_pick.py`).

## Why this shape

For new ELOC work, select on validation with `--val_path` ([dataset policy](../../research/dataset_policy.md)). Historical training-time scores (`Train_noaug.test`) pick the oracle checkpoint; the official numbers come only from `eval_dice.py` on saved maps. The December tests use the last-10 rule so no epoch is picked on the test sets.

## Shape

- **Rules:** oracle (best five-set epoch; supervisor, D15); in-domain pick (Kvasir + ClinicDB); last 10 evaluations (primary from 2 Dec); last evaluation.
- **Flip gap:** `flip_gap.py` - 1 − Dice between the upright mask and the flipped-back mask; rows append to `flip_gap.tsv`.
- `per_image_compare.py`, `sweep_summary.py`, `eta.py`, `gate_share.py`, `feature_flip_gap.py`, `grad_cos_check.py`: analyses.

Citations: `eval_dice.py:159`, `seed_summary.py:80`, `indomain_pick.py:62`.

## Connected to

- **owns:** `result_map/`, `flip_gap.tsv`, `feature_*.tsv`, summary text in `evidence/runs/`.
- **owned-by:** [execution](execution.md).
- **joins:** [training](training.md) (log format), [data](data.md).
- **looks-like-but-is-not:** `Test.py`, `eval_util.py` (upstream evaluation, kept for provenance).

## If you change this

- **Hits:** every reported number. A metric or rule change is a scientific change: record a decision first.
- **Does not hit:** training.

## Surfaces

| Surface | Role |
|---|---|
| `run_*.sh summary` | print the tables in `research/reports/` |
| `FCT_tracker.xlsx` | recomputes intervals from per-seed rows |

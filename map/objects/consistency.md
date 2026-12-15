---
type: object
cluster: consistency
universe: live
status: verified 2026-12-15
entity: Train_noaug.py:398
description: FCT itself - three supervised views, label-directed consistency, lag-or-margin - and the flips-only control it is tested against.
---

# FCT and the flip controls

FCT (flip-consistency training): each image is supervised upright, flipped left-right and flipped upside-down (the "views", 1/3 each), and the flipped predictions are pulled toward the upright one where the label says it is right. Lag-or-margin (`--fct_weit 8`, a = 2) sets that per-pixel weight. λ = 0.5. The paper arm is `S3LMUP` / `PRANETV2_S3LMUP`.

## Why this shape

Each part is a separate flag, so the dissection could switch parts off one at a time (views alone `--fct_weight 0`; no lag-or-margin `--fct_weit 5`). The controls (`--flip_control 1`) show the same orientations as plain augmentation, with the views' compute (3 passes) or the stock cost (1 pass), three or eight orientations.

## Shape

- `_fct_v2_step` (398-584): views, consistency, weights 0-8 (`--fct_weit`), a (`--fct_lm_a`), the pull to the upright (`--fct_up`); since 15 Dec also focal consistency (`--fct_focal`) and the pull between the flipped views (`--fct_pair_weight`), both default off and checked in `test_fct_step.py` ([DEC-29](../../research/decisions/DEC-29.md)).
- `_flip_control_step` (613-653), `_flip_each` (587), `_orient8_each` (594).
- Arms: see [research/experiments](../../research/experiments/_index.md).

Citations: `Train_noaug.py:510` (lag-or-margin), `Train_noaug.py:613`.

## Connected to

- **owns:** the FCT and control arms.
- **owned-by:** [training](training.md).
- **joins:** [evaluation](evaluation.md) (flip gap).
- **looks-like-but-is-not:** `--orientation_aug 1` (upstream rotation ±90° plus flips in `utils/dataloader.py`), the confounded baseline of EXP-03.

## If you change this

- **Hits:** every FCT or control run; `test_fct_step.py`, `test_flip_consistency.py`, `test_flip_control.py`; the claims in `research/claims/`.
- **Does not hit:** vanilla runs (`--fct 0 --flip_control 0`).

## Surfaces

| Surface | Role |
|---|---|
| `run_dissection.sh`, `run_lambda.sh`, `run_pranetv2_*.sh`, `run_pvt_flips.sh` | set its flags |

---
type: object
cluster: training
universe: live
status: verified 2026-12-14 against e54191e867
entity: Train_noaug.py
description: Symbol-level map of Train_noaug.py - line ranges, what each part does, which flags reach it.
---

# Train_noaug.py, symbol by symbol

The one training script for every arm and every network. With `--val_path`, evaluation selects on validation only. Without it the historical five-set path runs. Defaults reproduce vanilla Polyp-PVT; everything else is a flag.

Run `python -I _tools/sync_train_map.py` to check every range. Review prose and citations separately.

| Lines | Symbol | What it does | Flags that reach it |
|---|---|---|---|
| 144 | `TESTSETS` | the five test sets, in logging order | - |
| 145 | `HOST` | the network adapter, set from `--host` | `--host`, `--host_root` |
| 149-154 | `_hflip`, `_vflip` | flip a tensor left-right / upside-down | - |
| 157-167 | `_rng_snapshot`, `_rng_restore` | save and restore RNG so views share drop-path masks | `--fct_sync_rng` |
| 170-177 | `_prob` | sigmoid of the host's merged heads | - |
| 180-200 | `flip_consistency` | legacy flip-consistency loss (fct v1) | `--fct`, `--fct_vflip` |
| 203-230 | `_per_pixel_consistency` | per-pixel pull of a flipped view toward the upright one | `--fct_loss` |
| 233-242 | `_reduce`, `_wsum_reduce` | weighted means of per-pixel terms | - |
| 245-253 | `_error_weight` | soft error weight 1 − \|p_o − y\| (`--fct_weit 2`) | `--fct_weit` |
| 256-258 | `_flat_grad` | flattened gradient, for the gradient diagnostics | `--grad_diag` |
| 261-272 | `_parts` | split a batch for gradient accumulation | `--accum`, `--fct_sub` |
| 275-278 | `_fct_v2` | is this a views (v2) run? | `--fct`, `--fct_sup` |
| 282-290 | `_ema_update` | weight averaging | `--ema` |
| 294-321 | `test` | Dice on one test set at 352 (training-time score, not eval_dice) | - |
| 324-363 | `evaluate_all` | validation score when supplied, otherwise historical five-set mean | `--val_path` |
| 367-395 | `_flip_probs` | predictions of the flipped views | `--fct_vflip`, `--fct_all_scales` |
| 398-557 | `_fct_v2_step` | **FCT step**: three supervised views + consistency; lag-or-margin at line 497 (`fct_weit == 8`) | `--fct_weight` (λ), `--fct_weit`, `--fct_lm_a` (a), `--fct_up`, `--fct_flip_pull`, `--fct_loss`, `--fct_all_scales` |
| 560-564 | `_flip_each` | turn each sample by its own code (0 up, 1 LR, 2 UD) | `--flip_control` |
| 567-583 | `_orient8_each` | the eight symmetries of the square, code 4f + k | `--orientations 8` |
| 586-623 | `_flip_control_step` | **flips-only control / plain flips**: `--flip_passes` passes of different images, own generator seeded 1000003 + seed | `--flip_control`, `--flip_passes`, `--orientations` |
| 627-628 | `ELOC_ARMS` | orientation sets and mean/max aggregation | `--eloc_arm` |
| 631-634 | `_eloc_transform` | apply an orientation code | `--eloc_arm` |
| 637-643 | `_eloc_vector` | compute per-image losses | `--eloc_arm` |
| 646-693 | `_eloc_step` | aggregate views or dispatch active ERF | `--eloc_arm` |
| 696-734 | `_erf_step` | select masks and apply recovery supervision | `--erf_mode` |
| 737-933 | `train` | one epoch: picks the step, logs, evaluates, saves best / last / EMA | `--epoch`, `--eval_every`, `--amp`, `--clip` |
| 936-947 | `_save_indomain` | keep the best epoch on Kvasir + ClinicDB | `--save_indomain` |
| 950-1396 | `__main__` | arguments (952-1153), checks, model, loader, optimizer, loop | all |

**The defaults, which must not change** (D-rule: defaults reproduce vanilla): `--epoch 100`, `--lr 1e-4`, `--optimizer AdamW`, `--batchsize 16`, `--fct 0`, `--fct_weight 0.5`, `--fct_lm_a 2.0`, `--flip_control 0`, `--flip_passes 3`, `--orientations 3`, `--orientation_aug 0`, `--multiscale 1`, `--drop_path 0.1`, `--ema 0`, `--eval_every 1`.

Citations: `Train_noaug.py:497`, `Train_noaug.py:586`, `Train_noaug.py:952`.

## Connected to

- **owns:** the training-time scores in `logs_*.txt`; checkpoints in `model_pth/<run>/`.
- **owned-by:** the launchers `run_*.sh`.
- **joins:** [hosts](objects/hosts.md), [data](objects/data.md), [consistency](objects/consistency.md).
- **looks-like-but-is-not:** `Train.py` (the upstream script, with orientation augmentation; kept for provenance).

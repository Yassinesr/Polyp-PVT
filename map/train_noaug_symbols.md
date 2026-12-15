---
type: object
cluster: training
universe: live
status: verified 2026-12-15 (DEC-29 variants)
entity: Train_noaug.py
description: Symbol-level map of Train_noaug.py (1,442 lines) - line ranges, what each part does, which flags reach it.
---

# Train_noaug.py, symbol by symbol

The one training script for every arm and every network. It trains, evaluates every `--eval_every` epochs on the five test sets, and keeps checkpoints. Defaults reproduce vanilla Polyp-PVT; everything else is a flag.

Line ranges are checked by `_tools/check_records.py` (each `def` must still start on its line).

| Lines | Symbol | What it does | Flags that reach it |
|---|---|---|---|
| 144 | `TESTSETS` | the five test sets, in logging order | - |
| 145 | `HOST` | the network adapter, set from `--host` | `--host`, `--host_root` |
| 149, 153 | `_hflip`, `_vflip` | flip a tensor left-right / upside-down | - |
| 157-167 | `_rng_snapshot`, `_rng_restore` | save and restore RNG so views share drop-path masks | `--fct_sync_rng` |
| 170 | `_prob` | sigmoid of the host's merged heads | - |
| 180-200 | `flip_consistency` | legacy flip-consistency loss (fct v1) | `--fct`, `--fct_vflip` |
| 203-230 | `_per_pixel_consistency` | per-pixel pull of a flipped view toward the upright one | `--fct_loss` |
| 233-242 | `_reduce`, `_wsum_reduce` | weighted means of per-pixel terms | - |
| 245 | `_error_weight` | soft error weight 1 − \|p_o − y\| (`--fct_weit 2`) | `--fct_weit` |
| 256 | `_flat_grad` | flattened gradient, for the gradient diagnostics | `--grad_diag` |
| 261-272 | `_parts` | split a batch for gradient accumulation | `--accum`, `--fct_sub` |
| 275 | `_fct_v2` | is this a views (v2) run? | `--fct`, `--fct_sup` |
| 282 | `_ema_update` | weight averaging | `--ema` |
| 294-321 | `test` | Dice on one test set at 352 (training-time score, not eval_dice) | - |
| 324-366 | `evaluate_all` | five-set scores, the `mean:` line in the logs | `--val_path` |
| 367 | `_flip_probs` | predictions of the flipped views | `--fct_vflip`, `--fct_all_scales` |
| 398-584 | `_fct_v2_step` | **FCT step**: three supervised views + consistency; lag-or-margin at line 510 (`fct_weit == 8`); focal consistency (`--fct_focal`) and the pull between the flipped views (`--fct_pair_weight`, DEC-29) | `--fct_weight` (λ), `--fct_weit`, `--fct_lm_a` (a), `--fct_up`, `--fct_flip_pull`, `--fct_loss`, `--fct_all_scales`, `--fct_focal`, `--fct_pair_weight` |
| 587 | `_flip_each` | turn each sample by its own code (0 up, 1 LR, 2 UD) | `--flip_control` |
| 594 | `_orient8_each` | the eight symmetries of the square, code 4f + k | `--orientations 8` |
| 613-653 | `_flip_control_step` | **flips-only control / plain flips**: `--flip_passes` passes of different images, own generator seeded 1000003 + seed | `--flip_control`, `--flip_passes`, `--orientations` |
| 658, 664 | `_eloc_transform`, `_eloc_vector` | ELOC arms (A6 work): the eight square symmetries and a per-image PraNet-V2 loss per orientation | `--eloc_arm` |
| 673-720 | `_eloc_step` | ELOC step: scores the candidate orientations of a batch and trains on the selected one (A6 work) | `--eloc_arm` |
| 723-761 | `_erf_step` | ERF step: hard or persistent training-time error mining (A6 work) | `--erf_mode` |
| 764-962 | `train` | one epoch: picks the step, logs, evaluates, saves best / last / EMA | `--epoch`, `--eval_every`, `--amp`, `--clip` |
| 965-976 | `_save_indomain` | keep the best epoch on Kvasir + ClinicDB | `--save_indomain` |
| 979-1442 | `__main__` | arguments (980-1190), checks, model, loader, optimizer, loop | all |

**The defaults, which must not change** (D-rule: defaults reproduce vanilla): `--epoch 100`, `--lr 1e-4`, `--optimizer AdamW`, `--batchsize 16`, `--fct 0`, `--fct_weight 0.5`, `--fct_lm_a 2.0`, `--flip_control 0`, `--flip_passes 3`, `--orientations 3`, `--orientation_aug 0`, `--multiscale 1`, `--drop_path 0.1`, `--ema 0`, `--eval_every 1`.

Citations: `Train_noaug.py:510`, `Train_noaug.py:613`, `Train_noaug.py:980`.

## Connected to

- **owns:** the training-time scores in `logs_*.txt`; checkpoints in `model_pth/<run>/`.
- **owned-by:** the launchers `run_*.sh`.
- **joins:** [hosts](objects/hosts.md), [data](objects/data.md), [consistency](objects/consistency.md).
- **looks-like-but-is-not:** `Train.py` (the upstream script, with orientation augmentation; kept for provenance).

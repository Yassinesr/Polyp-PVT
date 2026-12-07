---
type: object
cluster: training
universe: live
status: verified 2026-12-06 at 5736f9efd
entity: Train_noaug.py
description: Symbol-level map of Train_noaug.py (1,222 lines) - line ranges, what each part does, which flags reach it.
---

# Train_noaug.py, symbol by symbol

The one training script for every arm and every network. It trains, evaluates every `--eval_every` epochs on the five test sets, and keeps checkpoints. Defaults reproduce vanilla Polyp-PVT; everything else is a flag.

Line ranges are checked by `_tools/check_records.py` (each `def` must still start on its line).

| Lines | Symbol | What it does | Flags that reach it |
|---|---|---|---|
| 143 | `TESTSETS` | the five test sets, in logging order | - |
| 144 | `HOST` | the network adapter, set from `--host` | `--host`, `--host_root` |
| 148, 152 | `_hflip`, `_vflip` | flip a tensor left-right / upside-down | - |
| 156-168 | `_rng_snapshot`, `_rng_restore` | save and restore RNG so views share drop-path masks | `--fct_sync_rng` |
| 169 | `_prob` | sigmoid of the host's merged heads | - |
| 179-199 | `flip_consistency` | legacy flip-consistency loss (fct v1) | `--fct`, `--fct_vflip` |
| 202-229 | `_per_pixel_consistency` | per-pixel pull of a flipped view toward the upright one | `--fct_loss` |
| 232-243 | `_reduce`, `_wsum_reduce` | weighted means of per-pixel terms | - |
| 244 | `_error_weight` | soft error weight 1 − \|p_o − y\| (`--fct_weit 2`) | `--fct_weit` |
| 255 | `_flat_grad` | flattened gradient, for the gradient diagnostics | `--grad_diag` |
| 260-271 | `_parts` | split a batch for gradient accumulation | `--accum`, `--fct_sub` |
| 274 | `_fct_v2` | is this a views (v2) run? | `--fct`, `--fct_sup` |
| 281 | `_ema_update` | weight averaging | `--ema` |
| 293-320 | `test` | Dice on one test set at 352 (training-time score, not eval_dice) | - |
| 323-358 | `evaluate_all` | five-set scores, the `mean:` line in the logs | `--val_path` |
| 362 | `_flip_probs` | predictions of the flipped views | `--fct_vflip`, `--fct_all_scales` |
| 393-552 | `_fct_v2_step` | **FCT step**: three supervised views + consistency; lag-or-margin at line 492 (`fct_weit == 8`) | `--fct_weight` (λ), `--fct_weit`, `--fct_lm_a` (a), `--fct_up`, `--fct_flip_pull`, `--fct_loss`, `--fct_all_scales` |
| 555 | `_flip_each` | turn each sample by its own code (0 up, 1 LR, 2 UD) | `--flip_control` |
| 562 | `_orient8_each` | the eight symmetries of the square, code 4f + k | `--orientations 8` |
| 581-618 | `_flip_control_step` | **flips-only control / plain flips**: `--flip_passes` passes of different images, own generator seeded 1000003 + seed | `--flip_control`, `--flip_passes`, `--orientations` |
| 621-801 | `train` | one epoch: picks the step, logs, evaluates, saves best / last / EMA | `--epoch`, `--eval_every`, `--amp`, `--clip` |
| 804-815 | `_save_indomain` | keep the best epoch on Kvasir + ClinicDB | `--save_indomain` |
| 818-1222 | `__main__` | arguments (820-1007), checks, model, loader, optimizer, loop | all |

**The defaults, which must not change** (D-rule: defaults reproduce vanilla): `--epoch 100`, `--lr 1e-4`, `--optimizer AdamW`, `--batchsize 16`, `--fct 0`, `--fct_weight 0.5`, `--fct_lm_a 2.0`, `--flip_control 0`, `--flip_passes 3`, `--orientations 3`, `--orientation_aug 0`, `--multiscale 1`, `--drop_path 0.1`, `--ema 0`, `--eval_every 1`.

Citations: `Train_noaug.py:492`, `Train_noaug.py:581`, `Train_noaug.py:820`.

## Connected to

- **owns:** the training-time scores in `logs_*.txt`; checkpoints in `model_pth/<run>/`.
- **owned-by:** the launchers `run_*.sh`.
- **joins:** [hosts](objects/hosts.md), [data](objects/data.md), [consistency](objects/consistency.md).
- **looks-like-but-is-not:** `Train.py` (the upstream script, with orientation augmentation; kept for provenance).

---
type: object
cluster: training
universe: live
status: verified 2026-12-14
entity: Train_noaug.py
description: The training script every arm runs through; defaults reproduce vanilla Polyp-PVT.
---

# Training

One script trains every arm on every network: `Train_noaug.py`. An arm is a set of flags; the launcher names the run (`<ARM>_s<seed>`). Symbol map: [train_noaug_symbols.md](../train_noaug_symbols.md).

## Why this shape

One script for all arms means a comparison differs only in its flags, and the defaults stay vanilla so old runs reproduce. New behaviour is always a new flag that defaults to off.

## Shape

- Step chosen per batch: vanilla supervised; `_fct_v2_step` (views and consistency, `--fct 1 --fct_sup 1`); `_flip_control_step` (`--flip_control 1`).
- ELOC uses `--eloc_arm` with validation and can dispatch `--erf_mode`. With `--val_path` the selection score comes from validation alone. The historical default evaluates the five test sets every `--eval_every` epochs; logs `mean:`; keeps `PolypPVT.pth` (best five-set epoch, the oracle), `last.pth`, optional EMA and in-domain checkpoints.
- Recipes: Polyp-PVT AdamW 1e-4, batch 16, `--epoch 100` (loop 1..99); PraNet-V2 Adam, batch 8, `--epoch 30`. Both: multi-scale, drop path 0.1, AMP, constant LR.

Citations: `Train_noaug.py:737`, `Train_noaug.py:950`.

## Connected to

- **owns:** `logs_<run>.txt` (via the launcher's `tee`), `model_pth/<run>/`.
- **owned-by:** [execution](execution.md).
- **joins:** [hosts](hosts.md), [data](data.md), [consistency](consistency.md), [evaluation](evaluation.md).
- **looks-like-but-is-not:** `Train.py`, the upstream script (orientation augmentation on); kept for provenance, used by no launcher.

## If you change this

- **Hits:** every run after the change; the tests `test_fct_step.py`, `test_flip_consistency.py`, `test_flip_control.py`; the server copy (fetched with `git show`). See [change impact](../effects/change_impact.md).
- **Does not hit:** finished runs and their logs.

## Surfaces

| Surface | Role |
|---|---|
| `run_*.sh` | call it |
| `indomain_pick.py`, `eta.py`, `check_progress.sh` | read its log format |
| `test_*.py` | import it |

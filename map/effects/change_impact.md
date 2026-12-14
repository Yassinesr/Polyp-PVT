---
type: index
description: Change impact - for each file or flag, what a change hits (runs, tests, reports, the server) and what it does not.
---

# What a change hits

Read the row before editing. "Science" means the change alters a result: record a decision in [research/decisions](../../research/decisions/_index.md) first, and never apply it to a finished experiment.

| Change | Science? | Hits | Tests to rerun | Does not hit |
|---|---|---|---|---|
| [ELOC and ERF](../objects/eloc.md) (627-734) | yes | A3–A6 and optional recovery | training controls and validation selection | existing checkpoints |
| [Cross-orientation probe](../../probe_cross_orientation.py) | diagnostic | pair categories and matched comparisons | self-test and frozen replay | training weights |
| A default in `Train_noaug.py` (952-1153) | **yes** | every later run; reproducibility of the [logged runs](../../research/artifacts/_index.md) | all four `test_*.py` | finished logs |
| `_fct_v2_step` (398-557), `--fct_weit`, `--fct_lm_a`, `--fct_weight` | **yes** | FCT arms (S3*, PRANETV2_S3*, ASGNET_S3LMUP); claims CLM-01..03 | `test_fct_step.py`, `test_flip_consistency.py` | vanilla, flip controls |
| `_flip_control_step` (586-623), `--flip_passes`, `--orientations` | **yes** | PRANETV2_FLIP3, PRANETV2_FLIP1, PRANETV2_ROT8, PVT_FLIP1; EXP-14..17; CLM-04..06 | `test_flip_control.py` | FCT arms |
| `_flip_each`, `_orient8_each` (560-583) | **yes** | the same control arms | `test_flip_control.py` | FCT arms |
| `evaluate_all` / `test` (294-363) or the log format | no, but | the oracle checkpoint pick; `indomain_pick.py`, `eta.py`, `check_progress.sh`, `sweep_summary.py`, `_tools/index_artifacts.py` all parse the logs | rerun the parsers on one log | official Dice (`eval_dice.py`) |
| `_save_indomain` (936-947) | no | in-domain checkpoints of runs from 2 Dec | `test_flip_control.py` | oracle checkpoints |
| `hosts.py` a host class | **yes** | every arm of that network | `test_hosts.py` | other hosts |
| `utils/dataloader.py` | **yes** | every run (sampling, multi-scale, `--orientation_aug`) | all four | - |
| `eval_dice.py` thresholds or measures | **yes** | every number in `research/reports/`; the tracker | recompute one report | training |
| `seed_summary.py` statistics | **yes** | every interval | recompute one report | training |
| `indomain_pick.py` rules | **yes** | EXP-12 and the December primaries (last 10) | rerun `--compare` on a finished pair | oracle numbers |
| a launcher `run_*.sh` | rules: **yes** | its experiment; the server copy if it is running | `bash -n` and [ELOC isolation tests](../objects/eloc.md#safe-launcher-previews) where applicable | other launchers |
| `flip_gap.py` | no | `flip_gap.tsv` rows from then on | one checkpoint | Dice |
| a file name or location at the root | no | the server's `git show` paths, launchers, parsers | `python -I _tools/links.py` | - |
| a report in `research/reports/` | it is evidence | the EXP record that quotes it (`_tools/stale.py` flags it) | `python -I _tools/stale.py` | code |
| `FCT_tracker.xlsx` | no | nothing reads it | - | - |

Flags never used by a live arm and safe to ignore: `--decay_rate`, `--decay_epoch` (inert: constant LR), `--fct_mode`, `--fct_sub`, `--save_every_epoch`.

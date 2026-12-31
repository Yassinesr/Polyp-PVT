# Polyp-PVT / FCT research repository

Do flips make a polyp network give the same mask in every orientation, or must it be told that its views agree? Flip-consistency training (FCT), tested on Polyp-PVT and PraNet-V2, built on the Polyp-PVT code of Bo Dong et al. ([README.md](README.md), upstream attribution). Read [research/state.md](research/state.md) first.

## Where things live

| Folder | What it holds |
|---|---|
| [research/](research/CONTEXT.md) | records: [state](research/state.md), [experiments](research/experiments/_index.md), [claims](research/claims/_index.md), [decisions](research/decisions/_index.md), [reports](research/reports/_index.md) (the canonical numbers), [raw evidence index](research/artifacts/_index.md) |
| [map/](map/CONTEXT.md) | what the code is: [object cards](map/objects/_index.md), [Train_noaug.py symbols](map/train_noaug_symbols.md), [change impact](map/effects/change_impact.md), [live/leftover/ghost](map/universes.md) |
| [workflows/](workflows/01_design/CONTEXT.md) | the pipeline: 01_design, 02_preregister, 03_implement, 04_run, 05_score, 06_synthesis |
| [evidence/](evidence/CONTEXT.md) | raw outputs, never edited: run logs (`logs/`), measurements, tables, launcher outputs |
| [_shared/](_shared/CONTEXT.md) | stable reference: schemas, ELOC configs, the validation overlap manifest |
| `_tools/`, [_meta/](_meta/MAINTENANCE.md) | index, link, record and staleness checks; the maintenance contract |
| repo root | the code and launchers, here on purpose ([map/code](map/code/CONTEXT.md) says why and sorts them by role); every other root file is a symlink to its home |

## Route by what just happened

| If | Go to | Then stop at |
|---|---|---|
| asked "where do we stand?" | [research/state.md](research/state.md) | its open decisions |
| asked whether something is true | [claims](research/claims/_index.md) | the claim's experiments |
| asked about a number | [experiments](research/experiments/_index.md) -> its report | the report |
| planning a new experiment | [01_design](workflows/01_design/CONTEXT.md) | the stage's check |
| changing code | [change impact](map/effects/change_impact.md), then [03_implement](workflows/03_implement/CONTEXT.md) | the CPU tests |
| a run finished on the server | [04_run](workflows/04_run/CONTEXT.md), then 05 and 06 | the stage's check |
| something looks inconsistent | [MAINTENANCE.md](_meta/MAINTENANCE.md) | `_tools` checks |

## Rules that never bend

- Do not change model architectures, losses, defaults, data splits, seeds, metrics or checkpoint rules of existing arms. New behaviour is a new flag, default off.
- Never edit raw evidence (`evidence/`, the `logs_*.txt` links to it, `result_map/`) or delete runs, checkpoints or datasets.
- Rules are fixed in the launcher header before the first run. Report every pre-registered result, met or not.
- Do not edit a launcher that is running on the server; the server fetches files with `git show`.
- PolypGen is scored only with the owner's go-ahead. The paper is [research/paper_kit](research/paper_kit/README.md); the older draft in BACFR is frozen.
- Where sources disagree, record the discrepancy; never silently pick a winner.
- Nothing moves to the next workflow stage until the last one's check passes.

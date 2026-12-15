# map - what the code is and what a change hits

One job: describe the code that exists, so a change can be planned without loading the training script in full.

## Inputs
- Reference (every run): `objects/` (one card per part of the code)
- Reference (every run): `effects/change_impact.md` (flag or file -> runs, tests and reports it touches)
- Reference (every run): `train_noaug_symbols.md` (line ranges in Train_noaug.py)
- Reference (every run): `universes.md` (live, leftover, ghost and dead files)

Do NOT load: the logs, `research/reports/`, or `result_map/`. The map describes code, not results.

## Process
For a known filename run `python -I _tools/locate.py NAME`. For an unfamiliar entry point use the [catalog](source_catalog.md).
1. Find the object card for the file you will change, then its row in `effects/change_impact.md`.
2. Read only the line range `train_noaug_symbols.md` gives, not the whole file.
3. A change to a default, a loss, a metric or a selection rule is a scientific change: stop and record a decision in `../research/decisions/` first.

## Outputs
- An edited card or impact row whenever the code it describes changes (same commit).

## Check
`python -I _tools/check_records.py` confirms every path and line range named here still exists and writes `check.md` beside this file; first line `pass` or `fail: <why>`.

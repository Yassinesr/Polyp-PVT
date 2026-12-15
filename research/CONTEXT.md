# research - the record library

One job: hold what was asked, what was run, what it showed and what was decided, one home per fact.

## Inputs
- Reference (every run): `state.md` (current status; read first)
- Reference (every run): `experiments/_index.md` (EXP records: hypothesis, arms, rule, report, raw evidence, verdict)
- Reference (every run): `claims/_index.md` (CLM records: what can be said, with its evidence)
- Reference (every run): `decisions/_index.md` (DEC records, mirrored in `artifacts/FCT_tracker.xlsx`)
- Working (this run): `reports/` (the experiment reports: the canonical numbers)
- Working (this run): `artifacts/_index.md` (generated index of every log and closed output)

Do NOT load: `history/` unless asked about the old framing; `notes/` unless doing a novelty check; `migration_progress.md` (the restructure log) unless changing the tree; the raw logs.

## Process
1. Numbers live only in `reports/`. A record quotes its report's verdict word for word and links it.
2. Where two sources disagree, the record lists the discrepancy and does not pick a winner.
3. A new experiment gets a report, then a row in `_tools/records_data.py`, then `python -I _tools/make_records.py`.

## Outputs
- `experiments/EXP-*.md` (generated), `claims/CLM-*.md`, `decisions/DEC-*.md`, `state.md`, `_index.md` files (generated).

## Check
`python -I _tools/check_records.py` and `python -I _tools/stale.py`; they write `check.md` here, first line `pass` or `fail: <why>`.

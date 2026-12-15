# 06_synthesis - update what the research says

One job: fold one new report into the records, the claims, the state and the tracker.

## Inputs
- Working (this run): `../../research/reports/<NAME>_1288.md` (the new report)
- Reference (every run): `../../research/state.md`
- Reference (every run): `../../research/claims/_index.md`

## Process
1. Add the experiment to `_tools/records_data.py`, run `python -I _tools/make_records.py`.
2. Update every claim the verdict touches (status and evidence), and `research/state.md`.
3. Mirror the new runs, comparison and decisions in FCT_tracker.xlsx.
4. Regenerate the indexes: `python -I _tools/index.py research/experiments research/claims research/decisions research/reports research/notes map/objects`.

## Outputs
- updated `research/` records and `research/artifacts/FCT_tracker.xlsx`

## Check
`python -I _tools/check_records.py`, `python -I _tools/stale.py` and `python -I _tools/links.py` all pass; write `check.md` here.

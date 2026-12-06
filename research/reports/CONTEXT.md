# reports - one report per experiment

One job: the canonical numbers. Each report names its launcher, its pre-set rule, its raw evidence and its verdict. Reports are evidence: never edit a number after the fact; add a dated note instead.

## Inputs
- Reference (every run): `../experiments/_index.md` (which report belongs to which EXP record)

## Process
1. Write a new report when an experiment's summary is in; quote the launcher's rule and the summary output.

## Outputs
- `<NAME>_1288.md` -> this folder

## Check
`python -I _tools/stale.py` flags the EXP record of any report changed after the record was written.

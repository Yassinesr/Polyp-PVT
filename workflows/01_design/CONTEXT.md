# 01_design - turn a question into a testable experiment

One job: write the hypothesis, the arms and the comparison for one experiment.

## Inputs
- Reference (every run): `../../research/state.md`
- Reference (every run): `../../research/claims/_index.md` (what is already settled)
- Reference (every run): `../../map/objects/consistency.md`
- Example (optional): `../../research/experiments/EXP-16.md` (a complete record)

Do NOT load: raw logs, `result_map/`, the history folder.

## Process
1. If the question is already answered by a claim, stop and say which.
2. Name the arms (existing run names where they exist), the network, the seeds (six, paired), the primary metric and rule.
3. Estimate GPU-hours from `research/artifacts/runs.tsv` (first and last step of a comparable run). No GPU run starts from this stage.

## Outputs
- a design note -> `../../research/notes/<date>_<topic>.md`

## Check
A person (you or the supervisor) reads the design note and says go or no-go; write `check.md` here with `pass` or `fail: <why>`.

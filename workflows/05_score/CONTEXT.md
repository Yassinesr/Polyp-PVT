# 05_score

## Inputs
- Reference (every run): `../../map/objects/evaluation.md`
- Working (this run): research/work/ID/04_run/output.md and its check.md from the repository root.

## Process
First run `python -I _tools/icm.py require ID 04_run` and read the approved 04_run/output.md. Recompute every registered metric from the locked manifest. Separate validation from external evaluation. Require owner approval for PolypGen.

## Outputs
Write `research/work/ID/05_score/output.md`. Link artifacts by revision and record deviations.

## Check
Check raw coverage and apply the exact registered decision rule. Link the canonical report. Record the verdict beside output.md using the [register](../../research/work/CONTEXT.md).

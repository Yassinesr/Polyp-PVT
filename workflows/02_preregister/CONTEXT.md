# 02_preregister

## Inputs
- Reference (every run): `../../research/dataset_policy.md`
- Working (this run): research/work/ID/01_design/output.md and its check.md from the repository root.

## Process
First run `python -I _tools/icm.py require ID 01_design` and read the approved 01_design/output.md. Commit the launcher header with arms, seeds, metrics, thresholds, failure handling and expected outputs. Record a decision and tracker entry.

## Outputs
Write `research/work/ID/02_preregister/output.md`. Link artifacts by revision and record deviations.

## Check
Verify the protocol commit precedes execution. Record the verdict beside output.md using the [register](../../research/work/CONTEXT.md).

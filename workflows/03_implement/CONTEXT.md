# 03_implement

## Inputs
- Reference (every run): `../../map/effects/change_impact.md`
- Working (this run): research/work/ID/02_preregister/output.md and its check.md from the repository root.

## Process
First run `python -I _tools/icm.py require ID 02_preregister` and read the approved 02_preregister/output.md. Read only affected symbol ranges. Add experimental flags disabled by default. Preserve all existing arms. Update cards and tests.

## Outputs
Write `research/work/ID/03_implement/output.md`. Link artifacts by revision and record deviations.

## Check
Run test_fct_step.py, test_flip_consistency.py, test_flip_control.py and test_hosts.py --stand_in_only with Python plus the new independent test. Record the verdict beside output.md using the [register](../../research/work/CONTEXT.md).

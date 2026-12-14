# research/artifacts responsibilities

## Inputs
- Reference (every run): `../../_tools/index_artifacts.py`
- Working (this run): the selected study, record or proposed change.

## Process
Index tracked logs and closed outputs from a complete checkout.

## Outputs
Generated runs.tsv and index.

## Check
Run python -I _tools/index_artifacts.py --check. Preserve uncertain completion states.

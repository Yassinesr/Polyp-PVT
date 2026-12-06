# 05_score - turn runs into the pre-registered numbers

One job: run the launcher's summary and write the experiment report.

## Inputs
- Working (this run): `../../evidence/runs/<name>_summary.txt`
- Reference (every run): the launcher header (the rule)
- Reference (every run): `../../map/objects/evaluation.md`

Do NOT load: other experiments' reports, except the one whose numbers are reused.

## Process
1. Recompute the primary from the raw logs (`indomain_pick.py --compare A B`) and confirm it matches the summary.
2. Write `research/reports/<NAME>_1288.md`: runs and checks, the pre-registered result with its verdict word for word from the rule, secondary rules, raw evidence.
3. PolypGen only with the go-ahead (DEC-24).

## Outputs
- `<NAME>_1288.md` -> `../../research/reports/`

## Check
A second recomputation (another person or script) agrees to the last digit; write `check.md` here.

# 02_preregister - fix the rule before any run

One job: write the decision rule where it cannot move: the launcher header, committed before the first run.

## Inputs
- Working (this run): `../../research/notes/` (the design note from 01_design)
- Reference (every run): `../../research/decisions/DEC-20.md` (primary rule of December tests)
- Example (optional): `../../run_pvt_flips.sh` (a header with its rules)

## Process
1. Write in the launcher header: comparison, primary metric and rule, what each interval outcome means, the secondary rules reported whatever they show.
2. Add a DEC record in `../../research/decisions/` and the same row in FCT_tracker.xlsx.
3. Commit and push before launching.

## Outputs
- `run_<name>.sh` header -> repo root; `DEC-NN.md` -> `../../research/decisions/`

## Check
`git log` shows the header commit is older than the first `logs_<arm>_s1.txt` line (`research/artifacts/runs.tsv`, first_step). Write `check.md` here.

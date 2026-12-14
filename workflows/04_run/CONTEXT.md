# 04_run - train on the server

One job: run the launcher on the GPUs and bring the logs back.

## Inputs
- Reference (every run): `../../map/objects/execution.md` (launchers, server workflow)
- Working (this run): `run_<name>.sh` (committed, with its rules)

## Process
1. For ELOC, verify the separate research/eloc worktree and use its locked revision. For historical deployments: `git fetch` and `git show origin/<branch>:<file> > <file>` for each changed file. Never overwrite a launcher that is running.
2. `DRY_RUN=1 bash run_<name>.sh 1` first, then `GPU=k nohup bash run_<name>.sh <seeds> > <name>_gpu<k>.out 2>&1 &`.
3. Watch with `bash check_progress.sh`. Push logs, `.out` and summary files on a result branch.
4. Keep ELOC results on research/eloc. For other work follow the approved integration path. After integration, move closed `*.out` and `*_summary.txt` into `evidence/runs/`, run `python -I _tools/index_artifacts.py`.

## Outputs
- `logs_<arm>_s<seed>.txt` -> repo root; closed outputs -> `../../evidence/runs/`

## Check
`python -I _tools/index_artifacts.py --check` passes and every arm shows the preregistered number of complete runs (six for historical six-seed comparisons) in `research/artifacts/_index.md`; write `check.md` here.

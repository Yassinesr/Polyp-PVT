# 04_run - train on the server

One job: run the launcher on the GPUs and bring the logs back.

## Inputs
- Reference (every run): `../../map/objects/execution.md` (launchers, server workflow)
- Working (this run): `run_<name>.sh` (committed, with its rules)

## Process
1. For ELOC, verify the separate research/eloc worktree and use its locked revision. For historical deployments: `git fetch` and `git show origin/<branch>:<file> > <file>` for each changed file. Never overwrite a launcher that is running.
2. For ELOC use the [preview instructions](../../map/objects/eloc.md#safe-launcher-previews) in the isolated worktree. Run `bash test_eloc_preview.sh` after updating. A preview prints its plan and exits. It does not check inputs or authorize execution. Use the registered launcher arguments for a separate real run only after approval. For any other launcher, check syntax with `bash -n script.sh`. Never assume an environment variable prevents execution.
3. Watch with `bash check_progress.sh`. Push logs, `.out` and summary files on a result branch.
4. Keep ELOC results on research/eloc. For other work follow the approved integration path. After integration, move closed `*.out` and `*_summary.txt` into `evidence/runs/`, run `python -I _tools/index_artifacts.py`.

## Outputs
- `logs_<arm>_s<seed>.txt` -> repo root; closed outputs -> `../../evidence/runs/`

## Check
`python -I _tools/index_artifacts.py --check` passes and every arm shows the preregistered number of complete runs (six for historical six-seed comparisons) in `research/artifacts/_index.md`; write `check.md` here.

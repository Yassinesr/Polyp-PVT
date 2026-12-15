# evidence - closed raw outputs

One job: keep the raw outputs of finished runs, never edited. This is the product layer (L4): new every run.

## Inputs
- Working (this run): what launchers wrote at the repo root while running: `logs_<RUN>.txt`, closed `*.out` and `*_summary.txt`, measurement JSON

## Process
1. Launchers write at the root while running (their paths are fixed in code and on the server).
2. Once a run is finished and merged, `git mv` each file to its home here and leave a relative symlink at the root path (`ln -s evidence/logs/logs_X.txt logs_X.txt`), so anything that reads the old path still works.
3. Files a launcher appends to (`tables/flip_gap.tsv`, `tables/feature_*.tsv`, `measurements/per_image_dice.csv`) already live here; their root paths are symlinks and appends go through them.
4. Never edit, re-run into, or delete a file here.

## Outputs
- `logs/` training and measurement logs (`logs_<RUN>.txt`, older `*.log`)
- `measurements/` measurement and diagnostic JSON, `per_image_dice.csv`
- `tables/` flip-gap and feature tables
- `runs/` launcher stdout and summary files

## Check
`python -I _tools/index_artifacts.py --check` passes (every log and file listed in `../research/artifacts/_index.md`).

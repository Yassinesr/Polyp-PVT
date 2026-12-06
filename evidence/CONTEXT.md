# evidence - closed raw outputs

One job: keep the raw outputs of finished runs, never edited.

## Inputs
- Working (this run): closed `*.out` and `*_summary.txt` files that launchers wrote at the repo root

## Process
1. Launchers write at the root while running; once a run is merged and finished, `git mv` its outputs to `runs/` (tables to `tables/`).
2. Never edit, re-run into, or delete a file here. Files a launcher appends to (`flip_gap.tsv`, `feature_*.tsv`, `per_image_dice.csv`) stay at the root.

## Outputs
- `runs/`, `tables/`

## Check
`python -I _tools/index_artifacts.py --check` passes (every file listed with its hash in `../research/artifacts/_index.md`).

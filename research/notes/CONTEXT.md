# notes - literature reviews and planning notes

One job: hold the novelty checks and design notes the experiments and claims lean on. Notes are not evidence; numbers come from `../reports/`.

## Inputs
- Reference (every run): `_index.md`

## Process
1. Novelty reports: links to this repository are relative; links to the BACFR repository point to commit e13e8c483b.
   - `FCT_novelty_multiview_consistency.md` (12 Nov 2026): prior work on multi-view supervision and consistency.
   - `FCT_novelty_feature_level_consistency.md` (1 Dec 2026): feature-level flip consistency; its pull was cancelled by EXP-11. Its CPU checks are in `../checks/`.
   - `NOVELTY_CHECK.md`, `novelty_notes/`: the November novelty check; `HOSTS_PLAN.md`: the host plan.
2. New design notes from [01_design](../../workflows/01_design/CONTEXT.md) go here as `<date>_<topic>.md`.

## Outputs
- `<date>_<topic>.md` -> this folder

## Check
`python -I _tools/index.py research/notes` lists every note.

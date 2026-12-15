# Maintenance contract

Start with [save locations](DESTINATIONS.md). Stage new root scripts before regenerating the catalog with `python -I _tools/source_catalog.py --write`.

## After every merged result branch (04_run)
1. Move closed `*.out` and `*_summary.txt` files from the root to `evidence/runs/` with `git mv`. Leave files a launcher appends to (`flip_gap.tsv`, `feature_*.tsv`, `per_image_dice.csv`) at the root.
2. `python -I _tools/index_artifacts.py`. Check: `--check` passes.

## After every new report (05_score, 06_synthesis)
1. Add the experiment to `_tools/records_data.py`; `python -I _tools/make_records.py`.
2. Update the claims the verdict touches, `research/state.md`, and the tracker (runs, comparison, decision).
3. `python -I _tools/index.py research/experiments research/claims research/decisions research/reports research/notes map/objects`.

## After every code change (03_implement)
1. Run `python -I _tools/sync_train_map.py --write` after training source edits. Inspect the diff and review prose citations. Update `map/train_noaug_symbols.md` line ranges and `map/effects/change_impact.md` in the same commit.
2. The four CPU tests pass.

## Before every push
```
python -I _tools/icm.py audit
python -I _tools/test_icm.py
python -I _tools/source_catalog.py
bash test_eloc_preview.sh
python -I _tools/links.py --skip result_map --skip dataset --skip model_pth --skip pretrained_pth
python -I _tools/sync_train_map.py
python -I _tools/check_records.py
python -I _tools/stale.py
python -I _tools/index_artifacts.py --check
```
All commands must pass. Only `check_records.py` writes `research/check.md`.

## Canonical homes (one fact, one home)

| Fact | Home | Mirrors |
|---|---|---|
| a result number | `research/reports/<NAME>.md` | EXP record (quoted verdict), tracker |
| current status | `research/state.md` | - |
| a claim and its status | `research/claims/CLM-*.md` | - |
| a decision | `research/decisions/DEC-*.md` | tracker Decisions sheet |
| per-run facts (epochs, finished, checkpoints) | the log; indexed in `research/artifacts/` | - |
| what the code does | the code; described in `map/` | - |

## Where sources disagree
Record the discrepancy in the claim or record that touches it; do not choose. Known: POLYPGEN_PER_IMAGE vs POLYPGEN pooled columns (CLM-01); commit 759515db7's message vs its summary file (CLM-02); STORY.md's framing vs the December results (CLM-03); the tracker's official-eval oracle numbers vs the reports' logged-score oracle numbers for R36, R37, R41.

## Physical layout
Code, launchers, logs, `model_pth/`, `result_map/`, `dataset/` stay at the root: launchers, parsers and the server read them by fixed paths. `results/README.md` maps the pre-restructure paths for comments in the code.

## ELOC structural audit, 14 December 2026

Base revision e54191e867. The six-stage workflow, record shelves and code map already existed. The branch adds a workspace contract, workflow catalog, design template, ELOC card and impact routing. No existing path moved. Fixed server paths, ignored worktree outputs and historical evidence remain in place. The project skill is pinned to [icm-architect 8bc2f56](https://github.com/RinDig/icm-architect/tree/8bc2f5610d3843b3ffa31a142effe6b6337fef3c) under `.agents/skills/icm-architect/` with its MIT license.

The original 23 failures came from obsolete line references. The audit used GitHub tree metadata for evidence path existence and actual source and record contents for range, hash and walk checks. It did not rehash the raw artifact collection or inspect untracked server files. Run the full checks above in the training checkout after syncing. New ELOC work stays on research/eloc in its own worktree. Never merge into main without owner approval.

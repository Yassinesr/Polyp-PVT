# Maintenance contract

What keeps this repository navigable. Each item names who does it and the check that proves it.

## After every merged result branch (04_run)
1. Give every new root file a home: `git mv` new `logs_<RUN>.txt` to `evidence/logs/`, closed `*.out` and `*_summary.txt` to `evidence/runs/`, measurement JSON to `evidence/measurements/`, and leave a relative symlink at the old root path (`ln -s evidence/logs/logs_X.txt logs_X.txt`). New scripts get a link in `map/code/<role>/`. Appended tables already live in `evidence/tables/` behind root symlinks.
2. `python -I _tools/index_artifacts.py`. Check: `--check` passes.

## After every new report (05_score, 06_synthesis)
1. Add the experiment to `_tools/records_data.py`; `python -I _tools/make_records.py`.
2. Update the claims the verdict touches, `research/state.md`, and the tracker (runs, comparison, decision).
3. `python -I _tools/index.py research/experiments research/claims research/decisions research/reports research/notes map/objects`.

## After every code change (03_implement)
1. Update `map/train_noaug_symbols.md` line ranges and `map/effects/change_impact.md` in the same commit.
2. The four CPU tests pass.

## Before every push
```
python -I _tools/links.py --skip result_map --skip dataset --skip model_pth --skip pretrained_pth
python -I _tools/check_records.py
python -I _tools/stale.py
python -I _tools/index_artifacts.py --check
```
All four exit 0. `check_records.py` and `stale.py` write `research/check.md`.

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

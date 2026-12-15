---
type: log
description: Progress of the ICM restructure of 6 Dec 2026, step by step, with commits.
---

# Restructure progress

Mode: ICM Restructure (icm-architect, commit 8bc2f5610). The owner approved moving files, updating everything and deleting useless files, with full autonomy, on 6 Dec 2026.

| Step | What | Commit | Check |
|---|---|---|---|
| 0 | Read-only audit and proposal | - | presented at the approval gate |
| 1 | Move documents to `research/` and closed outputs to `evidence/`; delete `.idea/`, `dataloader.py.bak`, tracked `.pyc` | 5736f9efd | links.py 0 broken |
| 1b | Backticked output names point to `evidence/` | 610297aae | links.py |
| 2 | `_tools/` and the raw-evidence index | 8e7f511c0 | byte-identical reruns |
| 3 | `map/` | d21ac40c1 | check_records.py |
| 4 | Records: experiments, claims, decisions, state | 1ee4a5724 | check_records.py, stale.py |
| 5 | Workflow stage contracts | 9ece70fd1 | check_records.py |
| 6 | AGENTS.md, CLAUDE.md, MAINTENANCE.md | b9400cf26 | AGENTS.md 36 lines |
| 7 | FCT_tracker.xlsx brought up to date | 2095f28ed | LibreOffice recalculation |
| 8 | Claims link reports; walk test; navigation benchmark; validation | 6 Dec | [validation.md](validation.md) |
| 9 | 15 Dec: every root file gets a home. 222 files move (logs to `evidence/logs/`, measurements to `evidence/measurements/`, tables to `evidence/tables/`, schemas and configs to `_shared/`, `MAINTENANCE.md` to `_meta/`, the tracker to `research/artifacts/`), each leaving a root symlink; code linked by role in `map/code/`; audit fixes (EXP-03 logs, state, hosts, diagnostics card, universes) | the 15 Dec restructure commit | SHA-256 parity of all 222 files; the four maintenance checks; CPU tests |

**Not moved, on purpose.** The code and launchers stay at the root: Python takes a script's import path from the folder of the file it runs, so a moved script run through a root symlink cannot import `hosts`, `lib` or `utils`; the server also fetches code by root path. `model_pth/`, `result_map/` and `dataset/` stay where the code reads them. Every other root path is now a symlink to its home ([map/code](../map/code/CONTEXT.md)).

**Not deleted, on purpose.** Leftover launchers and upstream files that reports or attribution still cite (see [map/universes.md](../map/universes.md)).

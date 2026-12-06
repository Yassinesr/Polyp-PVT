---
type: report
description: Validation of the 6 Dec 2026 restructure - tests, link and record checks, walk test, navigation benchmark (measured).
---

# Restructure validation (6 Dec 2026)

## Code and evidence untouched

`git diff --name-status -M a2596a5d0 HEAD -- '*.py' '*.sh' 'logs_*' 'lib/*' 'utils/*'`: only new files in `_tools/`, the four check scripts moved unchanged (R100) from `reports/checks/` to `research/checks/`, and the deleted dead files (`utils/dataloader.py.bak`, three tracked `.pyc`). No training, model, loss, metric, launcher or log file changed.

## CPU tests (run on 6 Dec, after the restructure)

| Test | Result |
|---|---|
| `python test_fct_step.py` | ALL MATCH |
| `python test_flip_consistency.py` | All FCT weight formula tests passed |
| `python test_flip_control.py` | TEST_FLIP_CONTROL PASSED |
| `python test_hosts.py --stand_in_only` | ALL OK (the full run needs the ../SAM2-UNet clone, absent here and before) |

Same results as the baseline taken before any change.

## Structure checks

- `python -I _tools/links.py --skip result_map --skip dataset --skip model_pth --skip pretrained_pth`: 117 files, 413 links and inputs, 0 broken.
- `python -I _tools/check_records.py`: pass. 18 experiments (every report, raw-evidence glob, arm log and related id exists), 11 claims, 25 decisions, every Train_noaug.py line range and map citation matches the code, AGENTS.md 36 lines, CLAUDE.md is `@AGENTS.md`, six stage contracts with Inputs/Process/Outputs/Check, stage inputs 700-2,650 tokens (budget 8,000). Output: [check.md](check.md).
- `python -I _tools/stale.py`: no stale records.
- `python -I _tools/index_artifacts.py` twice: byte-identical `runs.tsv` (md5 7c63b958...); `--check` passes.

## Walk test

From AGENTS.md, every claim's evidence (the reports it links) is 2 links away (AGENTS > reports index > report), and 3 by the claim route (AGENTS > claims index > claim > report). Limit 3: pass for all 11 claims.

## Navigation benchmark

The ten questions were fixed in the proposal before the structure was built. The answer markers in `_tools/nav_benchmark.py` were written afterwards, with the new structure in view. Breadth-first walk over markdown links from the entry file, at each revision. Bytes are of the files on the shortest path (about 4 bytes per token).

| # | Question | a2596a5d0 from README.md | a2596a5d0 from HANDOVER.md | HEAD from AGENTS.md |
|---|---|---|---|---|
| 1 | What is FCT's five-set gain over vanilla on Polyp-PVT, and where is the evidence? | not reachable | not reachable | 2 files, 6,992 B (AGENTS.md > _index.md) |
| 2 | Which launcher and flags produced PRANETV2_FLIP3? | not reachable | 1 files, 17,345 B (HANDOVER.md) | 3 files, 23,039 B (AGENTS.md > state.md > HANDOVER.md) |
| 3 | Which pre-registered FCT-vs-flips tests were met? | not reachable | 1 files, 17,345 B (HANDOVER.md) | 3 files, 6,669 B (AGENTS.md > state.md > CLM-06.md) |
| 4 | Which seeds of PVT_FLIP1 finished, and where are their logs? | not reachable | not reachable | 2 files, 11,234 B (AGENTS.md > _index.md) |
| 5 | What scoring rule is primary for the December tests? | not reachable | 1 files, 17,345 B (HANDOVER.md) | 2 files, 9,962 B (AGENTS.md > _index.md) |
| 6 | Which code lines implement lag-or-margin? | not reachable | not reachable | 2 files, 6,683 B (AGENTS.md > train_noaug_symbols.md) |
| 7 | If I change --flip_passes, which arms and tests are affected? | not reachable | 1 files, 17,345 B (HANDOVER.md) | 2 files, 5,708 B (AGENTS.md > change_impact.md) |
| 8 | What does plain flipping give PraNet-V2 on PolypGen? | not reachable | 1 files, 17,345 B (HANDOVER.md) | 3 files, 6,471 B (AGENTS.md > state.md > CLM-07.md) |
| 9 | What is the current open decision for the paper? | not reachable | 1 files, 17,345 B (HANDOVER.md) | 2 files, 5,426 B (AGENTS.md > state.md) |
| 10 | Which experiments ran with only one seed? | not reachable | not reachable | 2 files, 11,234 B (AGENTS.md > _index.md) |
| | **Answered by links** | **0/10**, 0 files, 0 B | **6/10**, 6 files, 104,070 B | **10/10**, 23 files, 93,418 B |

Reading:
- Before the restructure, the repository front page (the upstream README) led to no answer. HANDOVER.md answered 6 of 10, each by reading all 17 KB of it, and it was not linked from anywhere.
- After, AGENTS.md reaches all 10 in 2-3 files, 5-11 KB per answer, except question 2. That one still goes through HANDOVER.md, because the launcher commands are recorded only there and in the launcher header.
- The markers of questions 3 and 5 match phrasing written by the same author in both HANDOVER.md and the new records.
- Question 7, before, is generous. HANDOVER.md names `--flip_passes` and `test_flip_control.py` but does not say which arms a change hits, so the marker over-credits it.
- Measured by `python -I _tools/nav_benchmark.py a2596a5d0 README.md a2596a5d0 HANDOVER.md HEAD AGENTS.md`. This is a link-graph measure, not a timed agent trial.

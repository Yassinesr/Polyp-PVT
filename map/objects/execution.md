---
type: object
cluster: execution
universe: live
status: verified 2026-12-06
entity: run_*.sh
description: Launchers - one per experiment - and the server workflow that runs them.
---

# Execution (launchers and the server)

The [ELOC launcher family](eloc.md#safe-launcher-previews) uses script-specific arguments. The following description applies to historical seed sweeps only. Each historical sweep has a launcher whose header holds its pre-registered rules. It checks the data and the CPU tests, waits for a free GPU, trains each seed, writes maps and a flip-gap row, and has a `summary` mode that prints the result tables.

For the ELOC worktree use [safe launcher previews](eloc.md#safe-launcher-previews). The historical server instructions below apply to legacy runs only.

## Why this shape

The rules are fixed in the launcher before any run, committed, and quoted by the report. The server working copy (`~/projects/Polyp-PVT`) fetches single files with `git show`, so file paths at the repo root must not move.

## Shape

| Launcher | Experiment |
|---|---|
| `run_dissection.sh` | [EXP-01](../../research/experiments/EXP-01.md) |
| `run_1288.sh` | stages for every Polyp-PVT arm and the hosts; HGM stage is a ghost |
| `run_seeds.sh` | seed sweeps (EXP-05, EXP-08) |
| `run_lambda.sh` | [EXP-04](../../research/experiments/EXP-04.md) |
| `run_polypgen.sh` | [EXP-06](../../research/experiments/EXP-06.md) |
| `run_pranetv2_views.sh` | [EXP-09](../../research/experiments/EXP-09.md) |
| `run_pranetv2_flipcontrol.sh` | [EXP-14](../../research/experiments/EXP-14.md) |
| `run_pranetv2_orient.sh` | [EXP-15](../../research/experiments/EXP-15.md) |
| `run_pvt_flips.sh` | [EXP-16](../../research/experiments/EXP-16.md) |
| `run_fct_vs_flips_polypgen.sh` | [EXP-17](../../research/experiments/EXP-17.md) |
| `run_fct_v2.sh`, `run_final_1450.sh`, `run_aug_arms.sh`, `queue_sam2_tune.sh` | leftover (pilots, the 1,450 split, SAM2-UNet tuning) |
| `setup_hosts.sh` | clones the sibling networks |
| `check_progress.sh`, `eta.py` | progress of running arms |
| `clean_old_checkpoints.sh` | **deletes checkpoints**; no workflow calls it |
| `train.sh`, `test.sh` | upstream |

## Connected to

- **owns:** `evidence/runs/*.out` and `*_summary.txt` once closed (they are written at the root, then moved).
- **owned-by:** [workflows/04_run](../../workflows/04_run/CONTEXT.md).
- **joins:** [training](training.md), [evaluation](evaluation.md).

## If you change this

- **Hits:** the server, if it fetches the launcher while one is running (this killed a queue on 4 Dec). Never edit a launcher that is running.
- **Does not hit:** finished results.

## Surfaces

| Surface | Role |
|---|---|
| server `~/projects/Polyp-PVT` | runs them; `git show origin/<branch>:<file>` |

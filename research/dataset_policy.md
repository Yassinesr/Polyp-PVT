---
type: policy
description: Dataset usage policy for development diagnostics and experiments
created: 2026-12-07
---

# Dataset Policy: Development Diagnostics

## Purpose

This policy documents which datasets may be used during development work (diagnostics, debugging, exploratory analysis) versus final evaluation. It prevents test set contamination and maintains the integrity of held-out benchmarks.

## Dataset Inventory

The repository contains the following datasets under `dataset/`:

| Dataset | Type | Purpose | Location |
|---------|------|---------|----------|
| **TrainDataset** | Training | Model training | `dataset/TrainDataset/` |
| **TrainDataset1450** | Training | Alternate training set | `dataset/TrainDataset1450/` |
| **ValidationDataset** | Validation | Independent validation, checkpoint selection | `dataset/ValidationDataset/` |
| **TestDataset** | Test (5 sets) | Final evaluation, held-out | `dataset/TestDataset/` |
| **PolypGen** | Test (held-out hospital) | Generalization test, requires owner approval | `dataset/PolypGen/` |

### TestDataset Composition

TestDataset contains five benchmark sets from the literature:

1. **CVC-300** — held-out test
2. **CVC-ClinicDB** — in-domain test (shares source with training data)
3. **Kvasir** — in-domain test (shares source with training data)
4. **CVC-ColonDB** — held-out test
5. **ETIS-LaribPolypDB** — held-out test

**Note**: While Kvasir and CVC-ClinicDB are in TestDataset/, they are "in-domain" because training images come from the same two datasets. The three truly held-out sets are CVC-300, CVC-ColonDB, and ETIS-LaribPolypDB.

## Approved for Development

**Development diagnostics may use:**

- **TrainDataset** — always safe, used for training
- **TrainDataset1450** — alternate training set
- **ValidationDataset** — independent validation set (if present and documented as separate from test)

**Development diagnostics may NOT use:**

- **TestDataset** (all five sets) — reserved for final evaluation only
- **PolypGen** — requires explicit owner approval (see [DEC-24](decisions/DEC-24.md))

## Current Violations

The following scripts currently use TestDataset in development contexts:

1. **`diag_pipeline.py`** (lines 37, 218-221)
   - Hardcoded `TESTSETS` list includes all five test sets
   - `--splits test` runs inference on `./dataset/TestDataset/{testset}/images/`
   - **Fix**: Restrict default to `--splits train` or add `--splits val` for ValidationDataset

2. **`measure_A.py`, `measure_B.py`, `measure_C.py`**
   - Read predictions from `diag_pipeline.py` outputs
   - Indirectly depend on TestDataset if pipeline was run with `--splits test`
   - **Fix**: Ensure diagnostic predictions use only approved datasets

3. **Scripts that iterate TESTSETS** (various)
   - `flip_gap.py`, `Test.py`, `per_image_compare.py`, `indomain_pick.py`
   - These are analysis/reporting scripts, not development diagnostics
   - **Status**: Acceptable for final evaluation, not for iterative development

## Enforcement

### Before Running Diagnostics

1. **Check the data source**: Does the script read from `TestDataset/` or `PolypGen/`?
2. **Check the purpose**: Is this exploratory (development) or final evaluation?
3. **If development**: Redirect to TrainDataset or ValidationDataset

### Script Verification Pattern

```bash
# Check if a script uses test data
grep -n "TestDataset\|PolypGen\|TESTSETS" script_name.py

# Check actual dataset paths in the code
grep -n "dataset.*images\|dataset.*masks" script_name.py
```

### Safe Development Workflow

For mechanistic diagnostics (flip gap, calibration, etc.):

1. Use `diag_pipeline.py --splits train` → runs on TrainDataset only
2. Use `diag_pipeline.py --splits val` → runs on ValidationDataset (if available)
3. Reserve `--splits test` for final paper numbers only

For checkpoint selection during training:

1. Use `--val_path ./dataset/ValidationDataset` in `Train_noaug.py`
2. This selects checkpoints on independent validation data
3. Never select on TestDataset (causes overfitting to test)

## Existing Safeguards

The codebase already has some protections:

1. **Memory note** (an assistant memory file, not in this repository):
   - "PolypGen is scored only with the owner's go-ahead"
   - Already documented in [DEC-24](decisions/DEC-24.md)

2. **Rules in state.md**:
   - "PolypGen is scored only with your go-ahead"
   - Enforced across all scripts

3. **train.sh launchers**:
   - Some launchers refuse to run if `dataset/TestDataset/test` exists
   - Prevents accidental test contamination during training

## See Also

- [research/state.md](state.md) — current research status and rules
- [DEC-24](decisions/DEC-24.md) — PolypGen approval requirement
- [indomain_pick.py](../indomain_pick.py) — documents in-domain vs held-out split

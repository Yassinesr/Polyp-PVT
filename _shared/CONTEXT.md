# _shared - reference material every run reads

One job: hold the stable rules and schemas (the factory, L3). They change only by a decision, never by a run.

## Inputs
- Reference (every run): `schemas/PER_IMAGE_SCHEMA.md` (per-image score rows), `schemas/MEASUREMENT_PER_IMAGE.md` (per-image measurement protocol), `schemas/FINAL_DIAGNOSTICS_MANIFEST.md` (the diagnostics manifest)
- Reference (every run): `configs/config_A3_mean_d4.yaml`, `configs/config_A4_max_flip_only.yaml`, `configs/config_A5_eloc.yaml` (the ELOC arms A3-A5 written as configs, A6 work; documentation, no code reads them: the arms run from `--eloc_arm`)
- Reference (every run): `validation_overlap_manifest.json` (which validation images share a file name or hash with a test image; the record behind [VALIDATION_OVERLAP_AUDIT](../research/reports/VALIDATION_OVERLAP_AUDIT.md); no code reads it)

## Process
1. Their old root paths are symlinks here, for anything outside the tree that cites them; inside the tree, cite them by their path here.
2. A change to any file here is a decision: record it in `../research/decisions/`.

## Outputs
- None. Runs write to `../evidence/`.

## Check
`python -I _tools/links.py` resolves every link to and from this folder.

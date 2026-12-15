---
type: object
cluster: diagnostics
universe: leftover
status: verified 2026-12-15 (file headers and the reports that cite them)
entity: measure_*.py, probe_*.py, audit_*.py, run_erf_*.sh, run_eloc.sh, run_binary_attention*.sh and friends
description: The A6 / measurement work of 7-11 Dec - mechanistic measurements, validation-set selection, ELOC, ERF, binary attention, RFB3, external audits; closed, no method promoted.
---

# Diagnostics (A6 and measurement work)

The 7-11 Dec work that tried to explain why FCT helps and to find a better method. No method from it was promoted ([state](../../research/state.md)). Every script reads frozen checkpoints or source-only splits; none feeds the paper's FCT numbers. Links: [map/code/diagnostics](../code/CONTEXT.md).

## Why this shape

Each line of enquiry got its own launcher, its own probes and its own report. The scripts are kept because the reports cite them; extend none of them without a new decision.

## Shape (by line of enquiry)

| Line | Scripts | Report | Outputs |
|---|---|---|---|
| Mechanistic measurements A-H | `measure_A.py` ... `measure_H.py`, `measure_C_corrected.py`, `measure_F_extended.py`, `measurement_G_exact.py`, `diag_pipeline.py`, `final_diagnostics.py`, `run_diagnostics.sh`; tests `test_measure_F.py`, `test_measure_F_extended.py`, `test_measurement_G.py`, `test_measurements_cpu.py`, `test_measurements_extended.py`, `test_boundary_masks.py` | [PHASE1_VERIFICATION](../../research/reports/PHASE1_VERIFICATION.md), [AUDIT_ADDENDUM](../../research/reports/AUDIT_ADDENDUM_2026-12-09.md), [FINAL_DIAGNOSTIC_SYNTHESIS](../../research/reports/FINAL_DIAGNOSTIC_SYNTHESIS.md) | [evidence/measurements](../../evidence/CONTEXT.md); schemas in [_shared](../../_shared/CONTEXT.md) |
| Validation-set checkpoint selection | `eval_val_select.py`, `eval_val_select_standalone.py`, `select_val_checkpoints.py`, `select_val_checkpoints.sh`, `select_val_checkpoints_simple.sh`, `test_validation_enforcement.py` | [VALIDATION_OVERLAP_AUDIT](../../research/reports/VALIDATION_OVERLAP_AUDIT.md) | `_shared/validation_overlap_manifest.json` |
| ELOC (pick the orientation per batch) | `run_eloc.sh`, `eloc_results.py`, `verify_eloc.py` | [ELOC_SCREENING_DESIGN](../../research/reports/ELOC_SCREENING_DESIGN.md), [ELOC_SEED1_SCREENING_RESULTS](../../research/reports/ELOC_SEED1_SCREENING_RESULTS.md), [ELOC_SCREENING_CORRECTION](../../research/reports/ELOC_SCREENING_CORRECTION.md) | configs in `_shared/configs/` |
| ERF (training-time error recovery) | `run_erf_base.sh`, `run_erf_train.sh`, `run_erf_audit.sh`, `erf_split.py`, `probe_erf_gradients.py`, `probe_erf_root_cause.py`, `audit_erf_evidence.py`, `probe_region_recovery.py`, `probe_feature_recovery.py`, `probe_view_selector.py`, `probe_stage_decodability.py`, `audit_decodability_pairs.py` | [ERF_FEASIBILITY_DECISION](../../research/reports/ERF_FEASIBILITY_DECISION.md), [ERF_TRAINING_SCREEN](../../research/reports/ERF_TRAINING_SCREEN.md), [FAILURE_MECHANISM_INVESTIGATION](../../research/reports/FAILURE_MECHANISM_INVESTIGATION_2026-12-11.md) | server only |
| Binary attention | `run_binary_attention.sh`, `run_binary_attention_suite.sh`, `probe_flip_robustness.py`, `summarize_flip_probe.py` | [BINARY_ATTENTION_SCREEN](../../research/reports/BINARY_ATTENTION_SCREEN.md), [FLIP_SYSTEM_RESEARCH_PLAN](../../research/reports/FLIP_SYSTEM_RESEARCH_PLAN.md) | server only |
| RFB3 intervention | `probe_rfb3_intervention.py`, `run_rfb3_intervention_suite.sh` | [RFB3_INTERVENTION_PROTOCOL](../../research/reports/RFB3_INTERVENTION_PROTOCOL.md) | server only |
| External generalization, view fusion | `audit_external_generalization.py`, `run_external_generalization_suite.sh`, `analyze_fusion_deltas.py` | [EXTERNAL_GENERALIZATION_AUDIT_PROTOCOL](../../research/reports/EXTERNAL_GENERALIZATION_AUDIT_PROTOCOL.md), [MULTIVIEW_FUSION_EXTERNAL_ANALYSIS](../../research/reports/MULTIVIEW_FUSION_EXTERNAL_ANALYSIS_2026-12-11.md) | server only |

## Connected to

- **joins:** [training](training.md) (`--eloc_arm`, `--erf_mode`, `--binary_attention` flags in `Train_noaug.py`), [evaluation](evaluation.md).
- **looks-like-but-is-not:** FCT's own tests (`test_fct_step.py`, `test_flip_consistency.py`, `test_flip_control.py`, `test_hosts.py`): those are live.

## If you change this

- **Hits:** only the report of that line; the flags above if you touch `Train_noaug.py`.
- **Does not hit:** any FCT arm or paper number.

## Surfaces

| Surface | Role |
|---|---|
| the server's a6 branch | where these ran |
| `research/reports/` | the reports listed above |

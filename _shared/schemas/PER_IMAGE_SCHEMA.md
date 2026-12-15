# Per-Image Measurement Schema

This document describes the JSON schema for per-image measurement records stored by `measure_A.py`, `measure_B.py`, and `measure_C.py`.

## Usage

Add `--per-image-output <filename>.json` to any measurement script:

```bash
python measure_A.py --predictions diag_predictions_pvt.h5 \
    --output measurement_A_results.json \
    --per-image-output per_image_A.json

python measure_B.py --predictions diag_predictions_pvt.h5 \
    --per-image-output per_image_B.json

python measure_C.py --predictions diag_predictions_pvt.h5 \
    --per-image-output per_image_C.json
```

## Record Structure

Each per-image file contains an array of records, one per image:

```json
[
  {
    "image": "image_name.png",
    "seed": "s1",
    "split": "CVC-300",
    "network": "PVT",
    "checkpoint_prefix": "PVT_FLIP1",
    "metadata": { ... },
    "A1": { ... },
    "A2": { ... },
    ...
  },
  ...
]
```

### Common Fields (all measurements)

| Field | Type | Description |
|-------|------|-------------|
| `image` | string | Image filename |
| `seed` | string | Seed identifier (e.g., "s1", "s2") |
| `split` | string | Dataset split name (e.g., "CVC-300", "Kvasir") |
| `network` | string | Network architecture (e.g., "PVT", "PRANETV2") |
| `checkpoint_prefix` | string | Checkpoint identifier (e.g., "PVT_FLIP1") |

### Metadata Fields

#### Measurement A and B:

```json
"metadata": {
  "shape": [352, 352],
  "foreground_pixels": 12345,
  "foreground_fraction": 0.0998
}
```

#### Measurement C (includes error counts):

```json
"metadata": {
  "shape": [352, 352],
  "foreground_pixels": 12345,
  "foreground_fraction": 0.0998,
  "fn_I": 234,
  "fp_I": 567,
  "total_errors_I": 801
}
```

## Measurement A: Reflection Inconsistency and Calibration

### A1: Hard Flip Gap

```json
"A1": {
  "gap_H": 0.0234,
  "gap_V": 0.0189
}
```

### A2: Threshold-Dependent Disagreement

```json
"A2": {
  "thresholds": [0.3, 0.4, 0.5, 0.6, 0.7],
  "gaps_H": [0.045, 0.034, 0.023, 0.018, 0.015],
  "gaps_V": [0.038, 0.029, 0.019, 0.014, 0.012]
}
```

### A3: Threshold-Averaged Disagreement

```json
"A3": {
  "gap_H_mean": 0.0234,
  "gap_V_mean": 0.0189,
  "gap_H_std": 0.0045,
  "gap_V_std": 0.0038,
  "n_thresholds": 50
}
```

### A4: Soft Disagreement

```json
"A4": {
  "H": {
    "mae": 0.0123,
    "mse": 0.0004,
    "soft_dice_gap": 0.0234,
    "logit_l2": 0.456,
    "js_divergence": 0.0012
  },
  "V": {
    "mae": 0.0098,
    "mse": 0.0003,
    "soft_dice_gap": 0.0189,
    "logit_l2": 0.389,
    "js_divergence": 0.0009
  }
}
```

### A5: Calibration vs Spatial Disagreement

```json
"A5": {
  "disagreement_reduction_H": 12.34,
  "disagreement_reduction_V": 10.56,
  "mae_H_raw": 0.0234,
  "mae_H_norm": 0.0205,
  "mae_V_raw": 0.0189,
  "mae_V_norm": 0.0169,
  "auroc": {
    "I": 0.987,
    "H": 0.985,
    "V": 0.986
  },
  "average_precision": {
    "I": 0.945,
    "H": 0.943,
    "V": 0.944
  },
  "spearman_corr_H": 0.998,
  "spearman_corr_V": 0.997
}
```

## Measurement B: Numerical Floor and Spatial Instability

### B1: Identity Control

```json
"B1": {
  "mae": 0.0,
  "mse": 0.0,
  "max_diff": 0.0,
  "note": "Self-comparison - requires two independent forward passes for proper test"
}
```

### B2: Round-trip Control

```json
"B2": {
  "diff_H": 0.0,
  "diff_V": 0.0,
  "max_diff_H": 0.0,
  "max_diff_V": 0.0
}
```

### B3 and B5

```json
"B3": null,
"B5": null
```

Note: B3 (translation) and B5 (reflection vs translation) are explicitly skipped.

## Measurement C: Cross-View Error Complementarity

### C1: Correctness Patterns

```json
"C1": {
  "pairwise_IH": {
    "both_correct": 0.9456,
    "I_correct_H_wrong": 0.0123,
    "I_wrong_H_correct": 0.0098,
    "both_wrong": 0.0323
  },
  "pairwise_IV": {
    "both_correct": 0.9478,
    "I_correct_V_wrong": 0.0101,
    "I_wrong_V_correct": 0.0089,
    "both_wrong": 0.0332
  },
  "three_view": {
    "all_correct": 0.9389,
    "all_wrong": 0.0278,
    "at_least_one_correct": 0.9722
  },
  "foreground": {
    "both_correct_IH": 0.8956,
    "complementary_IH": 0.0567,
    "both_wrong_IH": 0.0477,
    "all_correct": 0.8834,
    "all_wrong": 0.0423
  },
  "background": {
    "both_correct_IH": 0.9678,
    "complementary_IH": 0.0145,
    "both_wrong_IH": 0.0177
  }
}
```

### C2: Shared vs Specific Errors

```json
"C2": {
  "shared_fn_area": 123,
  "shared_fp_area": 456,
  "shared_fn_fraction_of_I_fn": 0.526,
  "shared_fp_fraction_of_I_fp": 0.804,
  "specific_fn": {
    "I": 45,
    "H": 38,
    "V": 42
  },
  "specific_fp": {
    "I": 23,
    "H": 19,
    "V": 21
  },
  "correctable_errors": {
    "fn": 112,
    "fp": 111,
    "fn_fraction": 0.479,
    "fp_fraction": 0.196,
    "total_fraction": 0.278
  }
}
```

### C3: Best View Oracle

```json
"C3": {
  "dice_I": 0.9123,
  "dice_H": 0.9145,
  "dice_V": 0.9156,
  "best_dice": 0.9156,
  "best_view": "V",
  "oracle_improvement": 0.0033
}
```

### C4: Pixelwise Hard Oracle

```json
"C4": {
  "oracle_dice": 0.9389,
  "original_dice": 0.9123,
  "oracle_improvement": 0.0266,
  "dice_H": 0.9145,
  "dice_V": 0.9156
}
```

Note: `oracle_mask` is excluded from per-image output (large array).

### C5: Pixelwise Soft Oracle

```json
"C5": {
  "bce_oracle": 0.0234,
  "bce_I": 0.0345,
  "bce_improvement": 0.0111,
  "soft_dice_oracle": 0.9456,
  "soft_dice_I": 0.9234,
  "soft_dice_improvement": 0.0222,
  "hard_dice_oracle": 0.9389,
  "hard_dice_I": 0.9123,
  "hard_dice_improvement": 0.0266
}
```

Note: `oracle_mask_c5` is excluded from per-image output (large array).

### C6: Fusion Baselines

```json
"C6": {
  "dice_I": 0.9123,
  "dice_mean": 0.9234,
  "dice_median": 0.9245,
  "dice_majority": 0.9256,
  "improvement_mean": 0.0111,
  "improvement_median": 0.0122,
  "improvement_majority": 0.0133
}
```

## Use Cases

The per-image records enable:

1. **Stratification**: Group images by foreground fraction, error counts, or other metadata
2. **D-series measurements**: Spatial patterns of disagreement and complementarity
3. **E-series measurements**: Oracle reachability via learning
4. **F-series measurements**: Cross-condition robustness analysis
5. **Outlier detection**: Find images with unusual measurement values
6. **Correlation analysis**: Relationship between measurements within and across images
7. **Debugging**: Trace aggregate statistics back to specific images

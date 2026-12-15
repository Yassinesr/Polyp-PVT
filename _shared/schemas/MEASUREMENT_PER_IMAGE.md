# Per-Image Measurement Records

**Status**: Implemented in measure_A.py, measure_B.py, measure_C.py

## Quick Start

```bash
# Add --per-image-output to any measurement script
python measure_A.py --predictions diag_predictions_pvt.h5 \
    --per-image-output per_image_A.json

python measure_B.py --predictions diag_predictions_pvt.h5 \
    --per-image-output per_image_B.json

python measure_C.py --predictions diag_predictions_pvt.h5 \
    --per-image-output per_image_C.json
```

## What Gets Stored

Each per-image JSON file contains an array of records with:

1. **Image identifier**: `image`, `seed`, `split`, `network`, `checkpoint_prefix`
2. **Stratification metadata**: Image shape, foreground fraction, error counts (C only)
3. **All raw metrics** (A1-A5, B1-B2, C1-C6) before aggregation

Large arrays (oracle masks in C4/C5) are excluded to keep file sizes manageable.

## Output Format

```json
[
  {
    "image": "1.png",
    "seed": "s1",
    "split": "train",
    "network": "PVT",
    "checkpoint_prefix": "PVT_FLIP1",
    "metadata": {
      "shape": [352, 352],
      "foreground_pixels": 19217,
      "foreground_fraction": 0.155
    },
    "A1": {"gap_H": 0.0057, "gap_V": 0.0084},
    "A2": {...},
    "A3": {...},
    "A4": {...},
    "A5": {...}
  },
  ...
]
```

## Schema Documentation

See [PER_IMAGE_SCHEMA.md](PER_IMAGE_SCHEMA.md) for complete field descriptions.

## Use Cases

Per-image records enable:

- **D-series measurements**: Spatial patterns of disagreement
- **E-series measurements**: Oracle reachability via learning  
- **F-series measurements**: Cross-condition robustness
- **Stratification**: Group by foreground fraction, error counts
- **Outlier detection**: Find images with unusual measurements
- **Debugging**: Trace aggregate stats to specific images

## Implementation Notes

- Optional flag: only stored when `--per-image-output` is provided
- JSON format for universal tool compatibility
- All metrics use `default=float` serialization for NumPy types
- Measurement functions unchanged: storage added in `process_predictions()`
- Zero overhead when flag not used

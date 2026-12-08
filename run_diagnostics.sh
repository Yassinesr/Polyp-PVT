#!/bin/bash
# Master script to run complete Measurements A, B, C diagnostic pipeline
# Phase 3-5: Implementation → Smoke Test → Full Diagnostics

set -e

# Activate conda environment
source /home/yassine/anaconda3/bin/activate polyp-pvt

echo "============================================================"
echo "FCT Mechanistic Diagnostics - Measurements A-H"
echo "============================================================"
echo ""

# Configuration
NETWORKS="pvt pranetv2"
CHECKPOINTS_PVT="PVT_FLIP1"
CHECKPOINTS_PRANET="PRANETV2_FLIP1"
SEEDS="1,2,3,4,5,6"
CHECKPOINT_TYPE="val"  # Use validation-selected checkpoints
SPLITS="train,val"     # Development: train+val only (use --allow-test-data for pre-registered experiments)

# Smoke test mode (100 images per split)
SMOKE_TEST=0
if [ "$1" == "smoke" ]; then
    SMOKE_TEST=1
    SPLITS="train"
    echo "SMOKE TEST MODE: 100 training images only"
    echo ""
fi

# Step 1: Run inference pipeline (parallel on both GPUs)
echo "============================================================"
echo "Step 1: Shared Inference Pipeline"
echo "============================================================"
echo ""

if [ $SMOKE_TEST -eq 1 ]; then
    # Smoke test: sequential, 100 images
    echo "Running smoke test on PVT (GPU 0)..."
    CUDA_VISIBLE_DEVICES=0 python diag_pipeline.py \
        --network pvt \
        --checkpoints $CHECKPOINTS_PVT \
        --seeds 1 \
        --checkpoint_type $CHECKPOINT_TYPE \
        --splits $SPLITS \
        --max_images 100 \
        --output diag_predictions_smoke_pvt.h5

    echo ""
    echo "Running smoke test on PraNet-V2 (GPU 0)..."
    CUDA_VISIBLE_DEVICES=0 python diag_pipeline.py \
        --network pranetv2 \
        --checkpoints $CHECKPOINTS_PRANET \
        --seeds 1 \
        --checkpoint_type $CHECKPOINT_TYPE \
        --splits $SPLITS \
        --max_images 100 \
        --output diag_predictions_smoke_pranetv2.h5

    PRED_FILES="diag_predictions_smoke_*.h5"
else
    # Full run: parallel on both GPUs (GPU 0: PVT, GPU 1: PraNet-V2)
    echo "Starting parallel inference..."
    echo "  GPU 0: Polyp-PVT"
    echo "  GPU 1: PraNet-V2"
    echo ""

    # Launch both in background
    echo "Launching PVT on GPU 0..."
    CUDA_VISIBLE_DEVICES=0 python diag_pipeline.py \
        --network pvt \
        --checkpoints $CHECKPOINTS_PVT \
        --seeds $SEEDS \
        --checkpoint_type $CHECKPOINT_TYPE \
        --splits $SPLITS \
        --output diag_predictions_pvt_${CHECKPOINTS_PVT}.h5 \
        > logs_diag_pvt.txt 2>&1 &
    PID_PVT=$!

    echo "Launching PraNet-V2 on GPU 1..."
    CUDA_VISIBLE_DEVICES=1 python diag_pipeline.py \
        --network pranetv2 \
        --checkpoints $CHECKPOINTS_PRANET \
        --seeds $SEEDS \
        --checkpoint_type $CHECKPOINT_TYPE \
        --splits $SPLITS \
        --output diag_predictions_pranetv2_${CHECKPOINTS_PRANET}.h5 \
        > logs_diag_pranetv2.txt 2>&1 &
    PID_PRANET=$!

    # Wait for both to complete
    echo "Waiting for inference to complete..."
    echo "  PVT PID: $PID_PVT (log: logs_diag_pvt.txt)"
    echo "  PraNet PID: $PID_PRANET (log: logs_diag_pranetv2.txt)"
    echo ""

    wait $PID_PVT
    echo "✓ PVT inference complete"

    wait $PID_PRANET
    echo "✓ PraNet-V2 inference complete"

    PRED_FILES="diag_predictions_pvt_${CHECKPOINTS_PVT}.h5 diag_predictions_pranetv2_${CHECKPOINTS_PRANET}.h5"
fi

echo ""
echo "✓ Inference pipeline complete"
echo ""

# Step 2: Run Measurement A
echo "============================================================"
echo "Step 2: Measurement A - Reflection Inconsistency & Calibration"
echo "============================================================"
echo ""

python measure_A.py \
    --predictions $PRED_FILES \
    --output measurement_A_results.json

echo ""
echo "✓ Measurement A complete"
echo ""

# Step 3: Run Measurement B
echo "============================================================"
echo "Step 3: Measurement B - Numerical Floor & Spatial Instability"
echo "============================================================"
echo ""

python measure_B.py \
    --predictions $PRED_FILES \
    --output measurement_B_results.json

echo ""
echo "✓ Measurement B complete"
echo ""

# Step 4: Run Measurement C
echo "============================================================"
echo "Step 4: Measurement C - Cross-View Error Complementarity"
echo "============================================================"
echo ""

python measure_C.py \
    --predictions $PRED_FILES \
    --output measurement_C_results.json

echo ""
echo "✓ Measurement C complete"
echo ""

# Step 5: Run Measurement D
echo "============================================================"
echo "Step 5: Measurement D - Spatial Error Decomposition"
echo "============================================================"
echo ""

python measure_D.py \
    --predictions $PRED_FILES \
    --output measurement_D_results.json

echo ""
echo "✓ Measurement D complete"
echo ""

# Step 6: Run Measurement E
echo "============================================================"
echo "Step 6: Measurement E - Disagreement vs Accuracy"
echo "============================================================"
echo ""

python measure_E.py \
    --predictions $PRED_FILES \
    --output measurement_E_results.json

echo ""
echo "✓ Measurement E complete"
echo ""

# Step 7: Run Measurement F
echo "============================================================"
echo "Step 7: Measurement F - Incremental Information"
echo "============================================================"
echo ""

python measure_F.py \
    --predictions $PRED_FILES \
    --output measurement_F_results.json

echo ""
echo "✓ Measurement F complete"
echo ""

# Step 8: Run Measurement G
echo "============================================================"
echo "Step 8: Measurement G - Gradient Decomposition"
echo "============================================================"
echo ""

python measure_G.py \
    --help-integration

echo ""
echo "✓ Measurement G (integration check)"
echo ""

# Step 9: Run Measurement H
echo "============================================================"
echo "Step 9: Measurement H - Training Dynamics"
echo "============================================================"
echo ""

python measure_H.py

echo ""
echo "✓ Measurement H complete"
echo ""

# Summary
echo "============================================================"
echo "DIAGNOSTICS COMPLETE"
echo "============================================================"
echo ""
echo "Results files:"
echo "  - measurement_A_results.json"
echo "  - measurement_B_results.json"
echo "  - measurement_C_results.json"
echo "  - measurement_D_results.json"
echo "  - measurement_E_results.json"
echo "  - measurement_F_results.json"
echo "  - measurement_H_results.json"
echo ""
echo "Prediction files:"
for f in $PRED_FILES; do
    if [ -f "$f" ]; then
        SIZE=$(du -h "$f" | cut -f1)
        echo "  - $f ($SIZE)"
    fi
done
echo ""

if [ $SMOKE_TEST -eq 1 ]; then
    echo "SMOKE TEST COMPLETE - Review results before full run"
else
    echo "FULL DIAGNOSTICS COMPLETE"
    echo ""
    echo "Next: Analyze results and generate diagnostic report"
fi

#!/usr/bin/env bash
# Two-GPU runner for the matched PraNet-V2 validation orientation diagnostic.
# Uses existing raw best-five-set checkpoints only; no training is launched.
set -euo pipefail
cd "$(dirname "$0")"

OUT="${OUT:-runs/validation_orientation_3arm_2026-12-12}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-./model_pth}"
LOG_ROOT="${LOG_ROOT:-.}"
VAL_ROOT="${VAL_ROOT:-./dataset/ValidationDataset}"
AUDIT_MANIFEST="${AUDIT_MANIFEST:-runs/external_generalization_s1/manifest.json}"
PRANETV2_ROOT="${PRANETV2_ROOT:-../PraNet-V2/binary_seg}"

RESUME_ARGS=()
if [[ "${RESUME:-0}" == "1" ]]; then
  RESUME_ARGS+=(--resume)
elif [[ -e "$OUT" ]]; then
  echo "Refusing to reuse existing output directory: $OUT"
  echo "Set RESUME=1 to verify and skip completed arm/seed outputs."
  exit 1
fi

mkdir -p "$OUT"
COMMON=(
  --out "$OUT"
  --checkpoint-root "$CHECKPOINT_ROOT"
  --log-root "$LOG_ROOT"
  --val-root "$VAL_ROOT"
  --audit-manifest "$AUDIT_MANIFEST"
  --host-root "$PRANETV2_ROOT"
)

echo "Starting validation orientation diagnostic"
echo "  GPU 0: seeds 1,2,3"
echo "  GPU 1: seeds 4,5,6"
echo "  arms: PRANETV2_VANILLA PRANETV2_FLIP1 PRANETV2_S3LMUP"
echo "  images: locked ValidationDataset (162)"
echo "  checkpoint: raw PolypPVT.pth (best five-set epoch)"

CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 \
  python validation_orientation_diagnostic.py --run "${COMMON[@]}" \
  --seeds 1 2 3 "${RESUME_ARGS[@]}" > "$OUT/gpu0.log" 2>&1 &
PID0=$!

CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 \
  python validation_orientation_diagnostic.py --run "${COMMON[@]}" \
  --seeds 4 5 6 "${RESUME_ARGS[@]}" > "$OUT/gpu1.log" 2>&1 &
PID1=$!

set +e
wait "$PID0"; STATUS0=$?
wait "$PID1"; STATUS1=$?
set -e

if [[ $STATUS0 -ne 0 || $STATUS1 -ne 0 ]]; then
  echo "One or both GPU workers failed (GPU0=$STATUS0, GPU1=$STATUS1)."
  echo "Inspect $OUT/gpu0.log and $OUT/gpu1.log."
  echo "After correcting the issue, rerun with RESUME=1."
  exit 1
fi

python validation_orientation_diagnostic.py --aggregate --out "$OUT"
echo "Completed. Read $OUT/report.md"
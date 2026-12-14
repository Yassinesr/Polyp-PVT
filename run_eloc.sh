#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# Preview only: DRY_RUN=1 bash run_eloc.sh A6 0
source ./_tools/eloc_preview.sh || exit 2
arm="${1:?usage: bash run_eloc.sh baseline|A3|A4|A5|A6 GPU [RUN_ROOT]}"
gpu="${2:?GPU index required}"
root="${3:-runs/eloc_validated_s1}"
case "$arm" in baseline|A3|A4|A5|A6) ;; *) echo "Unknown arm $arm"; exit 2;; esac
export CUDA_VISIBLE_DEVICES="$gpu"
export PYTHONUNBUFFERED=1
host="${PRANETV2_ROOT:-../PraNet-V2/binary_seg}"
train="${ELOC_TRAIN:-./dataset/TrainDataset}"
val="${ELOC_VAL:-./dataset/ValidationDataset}"
test="${ELOC_TEST:-./dataset/TestDataset}"
eloc_preview 3 arm "$arm" gpu "$gpu" output "$root/$arm" train "$train" validation "$val" || exit 2
mkdir -p "$root"
out="$root/$arm"
mkdir "$out" || { echo "Refusing to overwrite $out; choose a fresh run root"; exit 1; }
common=(--host pranetv2 --host_root "$host" --seed 1 --optimizer Adam
        --lr 0.0001 --batchsize 8 --trainsize 352 --amp 1 --multiscale 1
        --clip 0.5 --accum 1 --fct 0 --fct_sup 0 --flip_control 0
        --orientation_aug 0 --ema 0 --save_indomain 0 --eval_every 1
        --train_path "$train" --val_path "$val" --test_path "$test")
{
  git rev-parse HEAD
  git -C "$host" rev-parse HEAD
  sha256sum "$host/models/res2net50_v1b_26w_4s-3cf99910.pth" | cut -d' ' -f1
  printf '%q ' "${common[@]}" --epoch 30; echo
} > "$out/recipe.txt"
python eloc_results.py manifest --train "$train" --val "$val" --test "$test" --out "$out/manifest.json"
extra=()
if [[ "$arm" != baseline ]]; then
  extra=(--eloc_arm "$arm")
  python verify_eloc.py 2>&1 | tee "$out/verification.log"
  # Every arm smoke-tests its real training path at all three scales.
  python Train_noaug.py "${common[@]}" "${extra[@]}" --epoch 2 --smoke_steps 1 \
    --train_save "$out/smoke/" 2>&1 | tee "$out/smoke.log"
  grep -q 'CHECKPOINT SELECTION: validation Dice only' "$out/smoke.log"
  grep -q "ELOC completed arm $arm" "$out/smoke.log"
  test -s "$out/smoke/PolypPVT.pth"
fi
cmd=(python Train_noaug.py "${common[@]}" "${extra[@]}" --epoch 30 --train_save "$out/checkpoints/")
printf '%q ' "${cmd[@]}" > "$out/command.txt"; echo >> "$out/command.txt"
date -u +%FT%TZ > "$out/start_utc.txt"
"${cmd[@]}" 2>&1 | tee "$out/train.log"
grep -q 'training finished: 29 epochs, best validation Dice' "$out/train.log"
grep -q 'CHECKPOINT SELECTION: validation Dice only' "$out/train.log"
if [[ "$arm" != baseline ]]; then grep -q "ELOC completed arm $arm" "$out/train.log"; fi
ck="$out/checkpoints/PolypPVT.pth"
test -s "$ck"
sha256sum "$ck" > "$out/checkpoint.sha256"
grep -E 'best [0-9.]+ epoch [0-9]+' "$out/train.log" | tail -1 > "$out/selected_epoch.txt"
if [[ "$arm" == A6 ]]; then
  date -u +%FT%TZ > "$out/COMPLETE"
  echo "COMPLETE (validation only): $out"
  exit 0
fi
python Test_maps.py --host pranetv2 --host_root "$host" --pth_path "$ck" \
  --data_root "$test" --save_root "$out/maps" 2>&1 | tee "$out/inference.log"
python eloc_results.py score --maps "$out/maps" --test "$test" --out "$out/scores.json" | tee "$out/scores.log"
date -u +%FT%TZ > "$out/COMPLETE"
echo "COMPLETE: $out"

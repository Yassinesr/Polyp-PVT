#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# Preview only: DRY_RUN=1 bash run_erf_base.sh 0 dataset/ERF_s1 runs/erf_s1/base
source ./_tools/eloc_preview.sh || exit 2
gpu="${1:?usage: bash run_erf_base.sh GPU SPLIT_ROOT RUN_ROOT}"
split="${2:?split root required}"
out="${3:?new run root required}"
host="${PRANETV2_ROOT:-../PraNet-V2/binary_seg}"
eloc_preview 3 arm A6 gpu "$gpu" split "$split" output "$out" || exit 2
export CUDA_VISIBLE_DEVICES="$gpu" PYTHONUNBUFFERED=1
python erf_split.py --out "$split" --verify
mkdir -p "$(dirname "$out")"
mkdir "$out" || { echo "Refusing overwrite $out"; exit 1; }
sha256sum "$split/split.json" | cut -d' ' -f1 > "$out/split.sha256"
{
 git rev-parse HEAD
 git -C "$host" rev-parse HEAD
 sha256sum "$host/models/res2net50_v1b_26w_4s-3cf99910.pth"
} > "$out/provenance.txt"
common=(--host pranetv2 --host_root "$host" --seed 1 --optimizer Adam
 --lr 0.0001 --batchsize 8 --trainsize 352 --amp 1 --multiscale 1
 --clip 0.5 --accum 1 --fct 0 --fct_sup 0 --flip_control 0
 --orientation_aug 0 --ema 0 --save_indomain 0 --eval_every 1
 --eloc_arm A6 --train_path "$split/base_fit" --val_path "$split/base_val"
 --test_path "$out/NO_BENCHMARK_ACCESS")
python verify_eloc.py 2>&1 | tee "$out/verification.log"
python Train_noaug.py "${common[@]}" --epoch 2 --smoke_steps 1 --train_save "$out/smoke/" 2>&1 | tee "$out/smoke.log"
grep -q 'CHECKPOINT SELECTION: validation Dice only' "$out/smoke.log"
grep -q 'ELOC completed arm A6' "$out/smoke.log"
test -s "$out/smoke/PolypPVT.pth"
cmd=(python Train_noaug.py "${common[@]}" --epoch 30 --train_save "$out/checkpoints/")
printf '%q ' "${cmd[@]}" > "$out/command.txt"; echo >> "$out/command.txt"
"${cmd[@]}" 2>&1 | tee "$out/train.log"
grep -q 'training finished: 29 epochs, best validation Dice' "$out/train.log"
grep -q 'CHECKPOINT SELECTION: validation Dice only' "$out/train.log"
grep -q 'ELOC completed arm A6' "$out/train.log"
sha256sum "$out/checkpoints/PolypPVT.pth" > "$out/checkpoint.sha256"
date -u +%FT%TZ > "$out/COMPLETE"
echo "COMPLETE: $out (source only)"

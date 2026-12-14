#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# Preview only: DRY_RUN=1 bash run_binary_attention.sh global 0
source ./_tools/eloc_preview.sh || exit 2
mode="${1:?global or spatial}"
gpu="${2:?GPU index}"
root="${3:-runs/binary_attention_s1}"
case "$mode" in global|spatial) ;; *) exit 2;; esac
export CUDA_VISIBLE_DEVICES="$gpu" PYTHONUNBUFFERED=1
host="${PRANETV2_ROOT:-../PraNet-V2/binary_seg}"
train="${ELOC_TRAIN:-./dataset/TrainDataset}"
val="${ELOC_VAL:-./dataset/ValidationDataset}"
eloc_preview 3 mode "$mode" gpu "$gpu" output "$root/$mode" train "$train" validation "$val" || exit 2
mkdir -p "$root"
out="$root/$mode"
mkdir "$out" || { echo "Refusing overwrite $out"; exit 1; }
printf '%s\n' "$mode" > "$out/attention_mode.txt"
python - "$train" "$val" "$out" <<'PY'
import json,sys
from pathlib import Path
from eloc_results import pairs
train,val,out=sys.argv[1:]
a,b=pairs(train),pairs(val)
assert len(a)==1288 and len(b)==162
assert not ({r[2] for r in a}&{r[2] for r in b})
old=json.loads(Path('runs/eloc_validated_s1/A6/manifest.json').read_text())
assert [list(r) for r in a]==old['train'] and [list(r) for r in b]==old['validation']
Path(out,'manifest.json').write_text(json.dumps(dict(train=a,validation=b),indent=2)+'\n')
PY
common=(--host pranetv2 --host_root "$host" --seed 1 --optimizer Adam
 --lr 0.0001 --batchsize 8 --trainsize 352 --amp 1 --multiscale 1
 --clip 0.5 --accum 1 --fct 0 --fct_sup 0 --flip_control 0
 --orientation_aug 0 --ema 0 --save_indomain 0 --eval_every 1
 --eloc_arm A6 --binary_attention "$mode" --train_path "$train" --val_path "$val"
 --test_path "$out/NO_BENCHMARK_ACCESS")
{
 git rev-parse HEAD
 git -C "$host" rev-parse HEAD
 sha256sum "$host/models/res2net50_v1b_26w_4s-3cf99910.pth" | cut -d' ' -f1
 printf '%q ' "${common[@]}" --epoch 30; echo
} > "$out/recipe.txt"
python - "$out" <<'PY'
from pathlib import Path
import sys
new=Path(sys.argv[1],'recipe.txt').read_text().splitlines()
old=Path('runs/eloc_validated_s1/A6/recipe.txt').read_text().splitlines()
assert new[1:3]==old[1:3], 'Host code/pretrained weight mismatch'
PY
python -m lib.binary_attention | tee "$out/verification.log"
python verify_eloc.py | tee -a "$out/verification.log"
python Train_noaug.py "${common[@]}" --epoch 2 --smoke_steps 1 --train_save "$out/smoke/" 2>&1 | tee "$out/smoke.log"
grep -q "Binary attention mode: $mode" "$out/smoke.log"
grep -q 'Binary attention legacy-forward equivalence PASS' "$out/smoke.log"
grep -q 'CHECKPOINT SELECTION: validation Dice only' "$out/smoke.log"
test -s "$out/smoke/PolypPVT.pth"
cmd=(python Train_noaug.py "${common[@]}" --epoch 30 --train_save "$out/checkpoints/")
printf '%q ' "${cmd[@]}" > "$out/command.txt"; echo >> "$out/command.txt"
"${cmd[@]}" 2>&1 | tee "$out/train.log"
grep -q "Binary attention mode: $mode" "$out/train.log"
grep -q 'training finished: 29 epochs, best validation Dice' "$out/train.log"
grep -q 'CHECKPOINT SELECTION: validation Dice only' "$out/train.log"
ck="$out/checkpoints/PolypPVT.pth"
test -s "$ck"
test "$(cat "$out/checkpoints/attention_mode.txt")" = "$mode"
sha256sum "$ck" > "$out/checkpoint.sha256"
grep -E 'best [0-9.]+ epoch [0-9]+' "$out/train.log" | tail -1 > "$out/selected_epoch.txt"
date -u +%FT%TZ > "$out/COMPLETE"
python probe_flip_robustness.py --run "$out" --host-root "$host" --out "$out/probe.json" 2>&1 | tee "$out/probe.log"
echo "COMPLETE: $out"

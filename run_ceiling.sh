#!/usr/bin/env bash
# DEC-40: can more flips replace consistency? Finished runs are skipped, so the same command resumes after a stop.
# Part 1, equal training cost (about 22 h with both GPUs):
#   CUDA_VISIBLE_DEVICES=0 bash run_ceiling.sh a      # PraNet-V2 with a stronger pull; Polyp-PVT flips 3x, seed 6
#   CUDA_VISIBLE_DEVICES=1 bash run_ceiling.sh b      # Polyp-PVT flips 3x, seeds 1-5
#   bash run_ceiling.sh status
#   CUDA_VISIBLE_DEVICES=0 bash run_ceiling.sh finish # measure and push
# Part 2, six times the training (about 29 h), only as DEC-40 says: a2, b2, status2, finish2
set -u -o pipefail
PN="--host pranetv2 --host_root ${PRANETV2_ROOT:-../PraNet-V2/binary_seg}"
BASE="--multiscale 1 --drop_path 0.1 --amp 1 --train_path ./dataset/TrainDataset/ --orientation_aug 0 --fct 0 --flip_control 1 --save_indomain 1"
ok() { [ -f "model_pth/$1/PolypPVT.pth" ] && [ -f "model_pth/$1/last.pth" ] && grep -q "^=== training finished.*five-set mean" "logs_$1.txt" 2>/dev/null; }
train() {   # run name, flags: exits the queue if the run does not finish
  local a=$1; shift
  if ok "$a"; then echo "=== skip $a, finished"; return; fi
  echo "=== $(date '+%F %T') train $a"
  python Train_noaug.py $BASE "$@" --train_save "./model_pth/$a/" 2>&1 | tee "logs_$a.txt"
  ok "$a" || { echo "!! STOPPED: $a did not finish; send the last 20 lines of logs_$a.txt"; exit 1; }
}
pvt()  { train "PVT_FLIP$1X_s$2" --seed "$2" --flip_passes 1 --lr_decay_epoch 0 --epoch "$3" --eval_every "$1"; }                          # as PVT_FLIP1, longer
pn2()  { train "PRANETV2_FLIP6X_s$1" --seed "$1" $PN --optimizer Adam --batchsize 8 --epoch 175 --eval_every 6 --flip_passes 3 --ema 0.999; }  # as PRANETV2_FLIP3, twice as long
fct()  {    # lambda, seed
  local a="PRANETV2_S3FUP_L$(( $1 * 10 ))_s$2"
  if ok "$a"; then echo "=== skip $a, finished"; return; fi
  UNW_LAMBDA=$1 SEED=$2 bash run_1288.sh pranetv2_s3fup
  ok "$a" || { echo "!! STOPPED: $a did not finish; send the last 20 lines of logs_$a.txt"; exit 1; }
}
pick() {    # lambda from the validation images; written once
  [ -s ceiling_lambda.txt ] && return
  local v=dataset/ValidationDataset m; m=$v/masks; [ -d $m ] || m=$v/gt
  [ "$(ls $v/images 2>/dev/null | wc -l)" = 162 ] && [ "$(ls $m 2>/dev/null | wc -l)" = 162 ] || { echo "!! $v must hold 162 images and their masks"; exit 1; }
  mkdir -p ceiling_valset/ValidationDataset; ln -sfn "$(realpath $v/images)" ceiling_valset/ValidationDataset/images; ln -sfn "$(realpath $m)" ceiling_valset/ValidationDataset/masks
  rm -f ceiling_val.tsv
  python mix_probe.py $PN --best_only 1 --test_path ./ceiling_valset/ --sets ValidationDataset --out ceiling_val.tsv \
    --arms PRANETV2_S3FUP_L80:3 PRANETV2_S3FUP_L160:3 PRANETV2_S3FUP_L320:3 || exit 1
  python lambda_pick.py ceiling_val.tsv > ceiling_lambda.tmp || exit 1
  mv ceiling_lambda.tmp ceiling_lambda.txt; cat ceiling_lambda.txt
}
tag()  { tail -1 ceiling_lambda.txt 2>/dev/null; }
status() {
  local n=0 t=0 a L="" ; for s in 1 2 3; do L="$L PRANETV2_S3FUP_L160_s$s PRANETV2_S3FUP_L320_s$s"; done; for s in 1 2 3 4 5 6; do L="$L PVT_FLIP3X_s$s"; done
  case "$(tag)" in L160|L320) for s in 4 5 6; do L="$L PRANETV2_S3FUP_$(tag)_s$s"; done ;; L80) ;; *) echo "pull strength not chosen yet: up to three more PraNet-V2 runs follow" ;; esac
  [ "${1:-}" = 2 ] && { L=""; for s in 1 2 3 4 5 6; do L="$L PVT_FLIP6X_s$s PRANETV2_FLIP6X_s$s"; done; }
  for a in $L; do t=$((t+1)); if ok "$a"; then n=$((n+1)); else echo "missing $a"; fi; done
  echo "RUNS FINISHED: $n of $t"; [ "$n" = "$t" ]
}
push() {    # table file(s) and log globs into evidence/, on main
  local w; w=$(mktemp -d)/push; git fetch origin main && GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach "$w" origin/main || { echo "!! no connection to GitHub; the rows are safe here, run the same command again"; exit 1; }
  cp $1 "$w/evidence/tables/"; cp $2 "$w/evidence/logs/"
  ( cd "$w" && git add -f evidence/tables evidence/logs && git commit -q -m "$3" && git push origin HEAD:main ) && echo PUSHED || echo "!! the push failed; the rows are safe here, run the same command again"
  git worktree remove --force "$w"
}
if [ "${1:-}" = a ]; then v=$(ls dataset/ValidationDataset/images 2>/dev/null | wc -l); [ "$v" = 162 ] || { echo "!! dataset/ValidationDataset has $v images, expected 162"; exit 1; }; fi   # before a day of training
n=$(ls dataset/TrainDataset/images 2>/dev/null | wc -l); [ "$n" = 1288 ] || { echo "!! dataset/TrainDataset has $n images, expected 1288"; exit 1; }
case "${1:-}" in
  a)  for s in 1 2 3; do fct 16 $s; fct 32 $s; done; pick
      case "$(tag)" in L160) for s in 4 5 6; do fct 16 $s; done ;; L320) for s in 4 5 6; do fct 32 $s; done ;; L80) echo "lambda 8 stays" ;; *) echo "!! no lambda chosen"; exit 1 ;; esac
      pvt 3 6 298; echo "QUEUE a FINISHED" ;;
  b)  for s in 1 2 3 4 5; do pvt 3 $s 298; done; echo "QUEUE b FINISHED" ;;
  a2) for s in 1 2 3 4 5 6; do pn2 $s; done; pvt 6 6 595; echo "QUEUE a2 FINISHED" ;;
  b2) for s in 1 2 3 4 5; do pvt 6 $s 595; done; echo "QUEUE b2 FINISHED" ;;
  status) status ;;
  status2) status 2 ;;
  finish) status || { echo "!! not all runs are finished; nothing measured"; exit 1; }
      T=$(tag); [ "$T" = L80 ] && X="" || X="PRANETV2_S3FUP_$T:6"
      [ -f ceiling_pvt.tsv ] || python mix_probe.py --arms PVT_FLIP1:6 PVT_FLIP3X:6 S3:6 S3FUP_L80:6 --out ceiling_pvt.tsv || exit 1
      [ -f ceiling_pn2.tsv ] || python mix_probe.py $PN --arms PRANETV2_FLIP1:6 PRANETV2_FLIP3:6 PRANETV2_S3:6 PRANETV2_S3FUP_L80:6 $X --out ceiling_pn2.tsv || exit 1
      { cat ceiling_pvt.tsv; tail -n +2 ceiling_pn2.tsv; } > ceiling.tsv
      push "ceiling.tsv ceiling_val.tsv ceiling_lambda.txt" "logs_PVT_FLIP3X_s?.txt logs_PRANETV2_S3FUP_L160_s?.txt logs_PRANETV2_S3FUP_L320_s?.txt" "DEC-40 part 1: flips at FCT's training cost, and a stronger pull on PraNet-V2" ;;
  finish2) status 2 || { echo "!! not all runs are finished; nothing measured"; exit 1; }
      [ -f ceiling2_pvt.tsv ] || python mix_probe.py --arms PVT_FLIP6X:6 --out ceiling2_pvt.tsv || exit 1
      [ -f ceiling2_pn2.tsv ] || python mix_probe.py $PN --arms PRANETV2_FLIP6X:6 --out ceiling2_pn2.tsv || exit 1
      { cat ceiling2_pvt.tsv; tail -n +2 ceiling2_pn2.tsv; } > ceiling2.tsv
      push "ceiling2.tsv" "logs_PVT_FLIP6X_s?.txt logs_PRANETV2_FLIP6X_s?.txt" "DEC-40 part 2: flips at six times the training" ;;
  *) echo "usage: run_ceiling.sh a|b|status|finish|a2|b2|status2|finish2"; exit 1 ;;
esac

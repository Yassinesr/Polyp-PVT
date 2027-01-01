#!/usr/bin/env bash
# DEC-45: the paper's main comparison with the epoch picked on the 162 validation images, never on a test set; and FCT without Eq. 4.
# Five runs per seed, about 18 h. Finished runs are skipped, so the same command resumes after a stop.
#   CUDA_VISIBLE_DEVICES=0 bash run_val.sh 1 3 5
#   CUDA_VISIBLE_DEVICES=1 bash run_val.sh 2 4 6
#   bash run_val.sh status
#   CUDA_VISIBLE_DEVICES=0 bash run_val.sh finish      # test sets are opened here, once, when all 30 runs are done
# DRY_RUN=1 prints the training commands only.
set -u -o pipefail
V=dataset/ValidationDataset; O=val_scores; PN="--host pranetv2 --host_root ${PRANETV2_ROOT:-../PraNet-V2/binary_seg}"
BASE="--multiscale 1 --drop_path 0.1 --amp 1 --train_path ./dataset/TrainDataset/ --val_path ./$V --orientation_aug 0"
FCT="--fct 1 --fct_sup 1 --fct_all_scales 1 --fct_loss bce --fct_sync_rng 1 --fct_weit 0"
ARMS="S3F_L80_VAL S3FUP_L80_VAL PVT_FLIP3X_VAL PRANETV2_S3FUP_L320_VAL PRANETV2_FLIP3_VAL"
die() { echo "!! $*"; exit 1; }
flags() { case "$1" in                                   # the flags of the runs in the paper; only --val_path is new
  S3F_L80_VAL)              echo "$FCT --fct_up 0 --fct_weight 8.0 --grad_diag 50" ;;          # FCT without Eq. 4
  S3FUP_L80_VAL)            echo "$FCT --fct_up 1 --fct_weight 8.0 --grad_diag 50" ;;
  PVT_FLIP3X_VAL)           echo "--fct 0 --flip_control 1 --flip_passes 1 --lr_decay_epoch 0 --epoch 298 --eval_every 3" ;;
  PRANETV2_S3FUP_L320_VAL)  echo "$PN --optimizer Adam --batchsize 8 --epoch 30 $FCT --fct_up 1 --fct_weight 32 --grad_diag 0" ;;
  PRANETV2_FLIP3_VAL)       echo "$PN --optimizer Adam --batchsize 8 --epoch 88 --fct 0 --flip_control 1 --eval_every 3" ;;
esac; }
ok() { [ -f "model_pth/$1/PolypPVT.pth" ] && [ -f "model_pth/$1/last.pth" ] && grep -q "^=== training finished.*validation Dice" "logs_$1.txt" 2>/dev/null; }
status() { local n=0 a s; for s in 1 2 3 4 5 6; do for a in $ARMS; do if ok "${a}_s$s"; then n=$((n+1)); else echo "missing ${a}_s$s $(grep -oE 'Epoch \[[0-9]+/[0-9]+\]' "logs_${a}_s$s.txt" 2>/dev/null | tail -1)"; fi; done; done; echo "RUNS FINISHED: $n of 30"; [ $n = 30 ]; }
case "${1:-}" in
status) status ;;
finish)
  status || die "not all runs are finished; the test sets stay closed"
  mkdir -p $O
  for g in pvt pn2; do
    if [ $g = pvt ]; then H=""; L="S3F_L80_VAL:6 S3FUP_L80_VAL:6 PVT_FLIP3X_VAL:6"; else H="$PN"; L="PRANETV2_S3FUP_L320_VAL:6 PRANETV2_FLIP3_VAL:6"; fi
    [ -s $O/index_$g.tsv ] || { rm -f $O/index_$g.part; python mix_probe.py $H --arms $L --out $O/index_$g.part || die "the index probe failed ($g)"; mv $O/index_$g.part $O/index_$g.tsv; }
  done
  { cat $O/index_pvt.tsv; tail -n +2 $O/index_pn2.tsv; } > $O/val_index.tsv; [ "$(wc -l < $O/val_index.tsv)" = "${ROWS:-47881}" ] || die "val_index.tsv has $(wc -l < $O/val_index.tsv) lines, expected ${ROWS:-47881}"
  for s in 1 2 3 4 5 6; do for a in $ARMS; do r=${a}_s$s; H=""; case $a in PRANETV2_*) H="$PN" ;; esac
    [ -f $O/maps_$r.done ] || { python Test_maps.py --pth_path model_pth/$r/PolypPVT.pth --save_root result_map/$r $H || die "maps of $r failed"; touch $O/maps_$r.done; }; done; done
  while read -r a b; do f=$O/val_five_${b}_vs_$a.txt; [ -s $f ] || { python seed_summary.py --seeds 1 2 3 4 5 6 --arms $a $b > $f.part || die "scoring $a and $b failed"; mv $f.part $f; }; done <<< "PVT_FLIP3X_VAL S3FUP_L80_VAL
PVT_FLIP3X_VAL S3F_L80_VAL
S3F_L80_VAL S3FUP_L80_VAL
PRANETV2_FLIP3_VAL PRANETV2_S3FUP_L320_VAL"
  w=$(mktemp -d)/push; git fetch origin main && GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach "$w" origin/main || die "no connection to GitHub; everything is saved, run the same command again"
  cp $O/val_index.tsv "$w/evidence/tables/"; cp $O/val_five_*.txt "$w/evidence/runs/"; for a in $ARMS; do cp logs_${a}_s?.txt "$w/evidence/logs/"; done
  ( cd "$w" && git add -f evidence && { git diff --cached --quiet || git commit -q -m "DEC-45: main comparison with epochs picked on validation images; FCT without Eq. 4"; } && git push origin HEAD:main ) && echo PUSHED || echo "!! the push failed; everything is saved, run the same command again"
  git worktree remove --force "$w" ;;
[1-6]*)
  [ "$(ls $V/images 2>/dev/null | wc -l)" = 162 ] || die "$V/images must hold 162 images"
  [ "$(ls dataset/TrainDataset/images 2>/dev/null | wc -l)" = 1288 ] || die "dataset/TrainDataset must hold 1,288 images"
  for s in "$@"; do for a in $ARMS; do r=${a}_s$s
    if ok $r; then echo "=== skip $r, finished"; continue; fi
    c="python Train_noaug.py $BASE --seed $s $(flags $a) --train_save ./model_pth/$r/"
    if [ "${DRY_RUN:-0}" = 1 ]; then echo "+ $c"; continue; fi
    echo "=== $(date '+%F %T') train $r"; $c 2>&1 | tee logs_$r.txt
    ok $r || die "STOPPED: $r did not finish; send the last 20 lines of logs_$r.txt"
  done; done; echo "SEEDS $* FINISHED" ;;
*) die "usage: bash run_val.sh <seeds> | status | finish" ;;
esac

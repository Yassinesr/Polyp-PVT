#!/usr/bin/env bash
# =============================================================================
#  Polyp-PVT: plain random flips at the stock cost, six seeds
# =============================================================================
#  Run PVT_FLIP1_s<seed>: the Polyp-PVT vanilla recipe of run_1288.sh (AdamW 1e-4, batch 16,
#  --epoch 100 so the loop runs 1..99, constant rate, evaluated every epoch), with each training
#  image turned at random to upright, left-right or upside-down before use:
#    --fct 0 --flip_control 1 --flip_passes 1 (--orientations 3 by default) --save_indomain 1
#  It is the PraNet-V2 arm PRANETV2_FLIP1 (research/reports/ORIENT_1288.md) on the second network. No weight
#  averaging: it showed no pre-registered gain on PraNet-V2, and scoring it every epoch costs time.
#
#  RULES, fixed on 4 Dec 2026 before any run (Dice points, seeds 1-6 paired, 95% t interval):
#    Primary    PVT_FLIP1 - PVT_VANILLA (the existing six runs), five-set mean, averaged over the last
#               10 evaluations (no epoch picked), from the scores the training script logs
#               (indomain_pick.py --compare). Interval above 0: flips help Polyp-PVT at no extra
#               cost. Below 0: they cost Dice. Otherwise: no difference shown at six seeds.
#    Secondary  reported whatever they show: the unseen mean (ColonDB, CVC-300, ETIS) under the
#               same rule; the epoch picked on Kvasir + ClinicDB; the last evaluation; the best
#               five-set epoch ("oracle", official eval_dice); the flip gap. Not a test: the views
#               alone (S3) against PVT_FLIP1. PolypGen only with your go-ahead.
#
#  ADDED 4 Dec 2026, after the six runs were launched and before any of them had finished or been
#  scored (no PVT_FLIP1 score seen):
#    FCT test   FCT (S3LMUP, the existing six runs) - PVT_FLIP1, five-set mean, averaged over the
#               last 10 evaluations, seeds 1-6 paired, 95% t interval. Interval above 0: FCT beats
#               plain flips on Polyp-PVT. Below 0: plain flips beat FCT. Otherwise: no difference
#               shown at six seeds.
#               Secondary, reported whatever they show: the unseen mean under the same rule; the
#               epoch picked on Kvasir + ClinicDB; the last evaluation; the oracle (official eval_dice).
#    Rule       a network gets an FCT claim only if its own pre-registered FCT test is above 0. Every
#               test is reported, including PraNet-V2's (FCT - random flips -0.03 [-1.04, +0.99]).
#
#  Each run: Train_noaug.py -> model_pth/<run>/ and logs_<run>.txt; Test_maps.py on PolypPVT.pth ->
#  result_map/<run>/; flip_gap.py -> one row in flip_gap.tsv.
#
#  Usage (about 2.5 h per run; about 8 h on two GPUs, 15 h on one):
#    GPU=0 nohup bash run_pvt_flips.sh 1 2 3 > pvtflips_gpu0.out 2>&1 &
#    GPU=1 nohup bash run_pvt_flips.sh 4 5 6 > pvtflips_gpu1.out 2>&1 &
#    (one GPU: GPU=0 nohup bash run_pvt_flips.sh > pvtflips_gpu0.out 2>&1 &)
#    bash check_progress.sh PVT_FLIP1
#    bash run_pvt_flips.sh summary 2>&1 | tee pvt_flips_summary.txt
#    DRY_RUN=1 bash run_pvt_flips.sh 1      # print the commands only
# =============================================================================
set -u -o pipefail
cd "$(dirname "$0")"
GPU="${GPU:-0}"
FORCE="${FORCE:-0}"
DRY_RUN="${DRY_RUN:-0}"
SETS="CVC-300 CVC-ClinicDB Kvasir CVC-ColonDB ETIS-LaribPolypDB"
COMMON="--multiscale 1 --drop_path 0.1 --amp 1 --train_path ./dataset/TrainDataset/"
FLAGS="--orientation_aug 0 --fct 0 --flip_control 1 --flip_passes 1 --save_indomain 1"
NAME=PVT_FLIP1

if [ "${1:-}" = summary ]; then
  echo "=== PRIMARY: plain flips (PVT_FLIP1) minus vanilla (PVT_VANILLA), and the secondary rules"
  python indomain_pick.py --compare PVT_FLIP1 PVT_VANILLA --n_ep 99
  echo
  echo "=== FCT TEST (added 4 Dec, before any PVT_FLIP1 score): FCT (S3LMUP) minus plain flips"
  python indomain_pick.py --compare S3LMUP PVT_FLIP1 --n_ep 99
  echo
  echo "=== Not a test: views alone (S3) minus plain flips"
  python indomain_pick.py --compare S3 PVT_FLIP1 --n_ep 99
  echo
  echo "=== Oracle checkpoints, official eval_dice: plain flips vs vanilla, then FCT vs plain flips"
  python seed_summary.py --seeds 1 2 3 4 5 6 --arms PVT_VANILLA PVT_FLIP1
  python seed_summary.py --seeds 1 2 3 4 5 6 --arms PVT_FLIP1 S3LMUP
  exit 0
fi
SEEDS="${*:-1 2 3 4 5 6}"

run() {   # print the command; execute it unless DRY_RUN=1
  echo "+ $*"
  [ "$DRY_RUN" = 1 ] || "$@"
}

if [ -d ./dataset/TestDataset/test ]; then
  echo "!! ./dataset/TestDataset/test exists. Move it away first."
  exit 1
fi
n=$(ls ./dataset/TrainDataset/images/ 2>/dev/null | wc -l)
if [ "$n" != 1288 ]; then
  echo "!! dataset/TrainDataset/images has $n files, expected 1288"
  exit 1
fi
python test_flip_control.py > /dev/null || { echo "!! test_flip_control.py failed: nothing launched"; exit 1; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU"

finished() {   # run name: the log says training finished and every test map exists
  grep -q "^=== training finished" "logs_$1.txt" 2>/dev/null || return 1
  local s n m
  for s in $SETS; do
    n=$(ls "./dataset/TestDataset/$s/masks/" 2>/dev/null | wc -l)
    m=$(ls "./result_map/$1/$s/" 2>/dev/null | wc -l)
    [ "$n" -gt 0 ] && [ "$m" -eq "$n" ] || return 1
  done
}

wait_gpu() {   # until physical GPU $GPU runs no compute process
  [ "$FORCE" = 1 ] || [ "$DRY_RUN" = 1 ] && return 0
  while [ -n "$(nvidia-smi --id="$GPU" --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]; do
    echo "=== $(date '+%F %T')  GPU $GPU busy, waiting"; sleep 600
  done
}

echo "=== $(date '+%F %T')  Polyp-PVT plain flips on GPU $GPU; seeds: $SEEDS"
for seed in $SEEDS; do
  arm="${NAME}_s$seed"
  if finished "$arm"; then echo "=== $arm already finished, skipped"; continue; fi
  wait_gpu
  echo "=== $(date '+%F %T')  train $arm"
  if [ "$DRY_RUN" = 1 ]; then
    echo "+ python Train_noaug.py $COMMON --seed $seed $FLAGS --train_save ./model_pth/$arm/ 2>&1 | tee logs_$arm.txt"
  else
    python Train_noaug.py $COMMON --seed "$seed" $FLAGS --train_save "./model_pth/$arm/" 2>&1 | tee "logs_$arm.txt"
    if ! grep -q "^=== training finished" "logs_$arm.txt"; then
      echo "!! $arm did not finish (see logs_$arm.txt); no maps, moving on"; continue
    fi
  fi
  run python Test_maps.py --pth_path "./model_pth/$arm/PolypPVT.pth" --save_root "./result_map/$arm" \
    || { echo "!! maps for $arm failed"; continue; }
  run python flip_gap.py --pth_path "./model_pth/$arm/PolypPVT.pth" --out flip_gap.tsv
  echo "=== $(date '+%F %T')  done $arm"
done
echo "=== $(date '+%F %T')  finished on GPU $GPU; when all six are done: bash run_pvt_flips.sh summary"

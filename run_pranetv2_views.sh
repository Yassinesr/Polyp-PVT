#!/usr/bin/env bash
# =============================================================================
#  PraNet-V2 with the three flipped views alone (no consistency), six seeds
# =============================================================================
#  Run PRANETV2_S3_s<seed>: PraNet-V2's FCT runs (PRANETV2_S3LMUP_s1-6) without the
#  consistency term, as the views-alone arm S3 is defined on Polyp-PVT:
#    --multiscale 1 --drop_path 0.1 --amp 1 --train_path ./dataset/TrainDataset/ --seed N
#    --host pranetv2 --host_root $PRANETV2_ROOT --optimizer Adam --batchsize 8 --epoch 30
#    --orientation_aug 0 --fct 1 --fct_sup 1 --fct_all_scales 1 --fct_loss bce
#    --fct_sync_rng 1 --fct_weight 0
#  i.e. the upright view and both flips, each supervised at weight 1/3, lambda = 0, no pulls.
#  Checkpoint selection: the five-set test mean, as every reference run (--val_path "" is
#  passed whenever Train_noaug.py has that flag).
#
#  Planned test (fixed before the runs, 30 Nov): FCT minus views alone on PraNet-V2,
#  seeds 1-6 paired, five-set mean. If its 95% interval is above 0, the paper claims that
#  the consistency adds Dice on PraNet-V2. The result is reported either way.
#
#  Each run: Train_noaug.py -> model_pth/<run>/ and logs_<run>.txt, Test_maps.py on
#  PolypPVT.pth -> result_map/<run>/, flip_gap.py -> one row appended to flip_gap.tsv.
#  Before each run it waits until the GPU runs no compute process (FORCE=1 skips). A run whose
#  log has '=== training finished' and whose maps are complete is skipped, so re-running resumes.
#
#  Usage (about 2 h per run):
#    GPU=0 nohup bash run_pranetv2_views.sh 1 2 3 > pranetv2_views_gpu0.out 2>&1 &
#    GPU=1 nohup bash run_pranetv2_views.sh 4 5 6 > pranetv2_views_gpu1.out 2>&1 &
#    bash run_pranetv2_views.sh summary 2>&1 | tee pranetv2_views_summary.txt
#    DRY_RUN=1 bash run_pranetv2_views.sh 1      # print the commands only
# =============================================================================
set -u -o pipefail
cd "$(dirname "$0")"
GPU="${GPU:-0}"
FORCE="${FORCE:-0}"
DRY_RUN="${DRY_RUN:-0}"
ROOT="${PRANETV2_ROOT:-../PraNet-V2/binary_seg}"
HOST=(--host pranetv2 --host_root "$ROOT")
SETS="CVC-300 CVC-ClinicDB Kvasir CVC-ColonDB ETIS-LaribPolypDB"
COMMON="--multiscale 1 --drop_path 0.1 --amp 1 --train_path ./dataset/TrainDataset/"
RECIPE="--optimizer Adam --batchsize 8 --epoch 30"
VIEWS="--orientation_aug 0 --fct 1 --fct_sup 1 --fct_all_scales 1 --fct_loss bce --fct_sync_rng 1 --fct_weight 0"
VAL=()
grep -q "'--val_path'" Train_noaug.py && VAL=(--val_path "")

if [ "${1:-}" = summary ]; then
  echo "=== PRANETV2_S3 (views alone) vs PRANETV2_VANILLA"
  python seed_summary.py --seeds 1 2 3 4 5 6 --arms PRANETV2_VANILLA PRANETV2_S3
  echo "=== PRANETV2_S3LMUP (FCT) vs PRANETV2_S3 (views alone): the planned test"
  python seed_summary.py --seeds 1 2 3 4 5 6 --arms PRANETV2_S3 PRANETV2_S3LMUP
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
if [ ! -f "$ROOT/lib/pranet.py" ] || [ ! -f "$ROOT/models/res2net50_v1b_26w_4s-3cf99910.pth" ]; then
  echo "!! PraNet-V2 clone or its Res2Net weights not found under $ROOT (bash setup_hosts.sh pranetv2)"
  [ "$DRY_RUN" = 1 ] || exit 1
fi
python test_fct_step.py > /dev/null || { echo "!! test_fct_step.py failed: nothing launched"; exit 1; }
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

echo "=== $(date '+%F %T')  PraNet-V2 views alone on GPU $GPU; seeds: $SEEDS"
for seed in $SEEDS; do
  arm="PRANETV2_S3_s$seed"
  if finished "$arm"; then echo "=== $arm already finished, skipped"; continue; fi
  wait_gpu
  echo "=== $(date '+%F %T')  train $arm"
  if [ "$DRY_RUN" = 1 ]; then
    echo "+ python Train_noaug.py $COMMON --seed $seed ${HOST[*]} $RECIPE $VIEWS ${VAL[@]+--val_path \"\"} --train_save ./model_pth/$arm/ 2>&1 | tee logs_$arm.txt"
  else
    python Train_noaug.py $COMMON --seed "$seed" "${HOST[@]}" $RECIPE $VIEWS ${VAL[@]+"${VAL[@]}"} \
      --train_save "./model_pth/$arm/" 2>&1 | tee "logs_$arm.txt"
    if ! grep -q "^=== training finished" "logs_$arm.txt"; then
      echo "!! $arm did not finish (see logs_$arm.txt); no maps, moving on"; continue
    fi
  fi
  run python Test_maps.py --pth_path "./model_pth/$arm/PolypPVT.pth" --save_root "./result_map/$arm" "${HOST[@]}" \
    || { echo "!! maps for $arm failed"; continue; }
  run python flip_gap.py --pth_path "./model_pth/$arm/PolypPVT.pth" --out flip_gap.tsv "${HOST[@]}"
  echo "=== $(date '+%F %T')  done $arm"
done
echo "=== $(date '+%F %T')  finished on GPU $GPU; when both GPUs are done: bash run_pranetv2_views.sh summary"

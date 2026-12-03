#!/usr/bin/env bash
# =============================================================================
#  PraNet-V2: plain random flips and eight orientations at the stock cost, six seeds, ONE GPU
# =============================================================================
#  Two arms. Both use the vanilla recipe: one ordinary batch of 8 per optimizer step, --epoch 30
#  (the loop runs 1..29), evaluated every epoch. Each training image is turned at random before use:
#    PRANETV2_FLIP1  --flip_control 1 --flip_passes 1 --orientations 3: upright, left-right or
#                    upside-down, uniformly. This is standard flip augmentation: the views' three
#                    orientations at a third of their compute per step.
#    PRANETV2_ROT8   --flip_control 1 --flip_passes 1 --orientations 8: one of the eight exact
#                    symmetries of the square (flips and quarter turns, no interpolation).
#  Both also take --ema 0.999 --save_indomain 1, as the control and the fresh views did.
#  Runs alternate FLIP1 s1, ROT8 s1, FLIP1 s2, ... on one GPU, so a stopped queue leaves pairs.
#
#  RULES, fixed on 3 Dec 2026 before any run (Dice points, seeds 1-6 paired, 95% t interval):
#    Step 1  Plain flips at the stock cost.
#            Primary: FLIP1 - vanilla (the existing PRANETV2_VANILLA runs), five-set mean, averaged
#            over the last 10 evaluations (no epoch picked). Interval above 0: flips help at no
#            extra cost.
#            Secondary: FLIP1 - FLIP3 (stock cost minus three times the compute per step, same
#            flips). Interval below 0: the extra compute matters. Otherwise no compute effect is shown.
#    Step 2  Eight orientations.
#            Primary: ROT8 - FLIP1, same rule. Above 0: more orientations add Dice. Below 0: they
#            cost Dice. Otherwise no difference is shown at six seeds.
#    Both    Secondary, reported whatever they show:
#              - the unseen mean (ColonDB, CVC-300, ETIS);
#              - the epoch picked on Kvasir + ClinicDB;
#              - the last evaluation;
#              - the best five-set epoch ("oracle", official eval_dice);
#              - PolypGen, only with your go-ahead.
#
#  Each run: Train_noaug.py -> model_pth/<run>/ and logs_<run>.txt; Test_maps.py on PolypPVT.pth ->
#  result_map/<run>/; flip_gap.py -> one row in flip_gap.tsv.
#
#  Usage (about 1 h per run, 12 runs, about 12-13 h on one GPU):
#    GPU=0 nohup bash run_pranetv2_orient.sh > orient_gpu0.out 2>&1 &
#    bash check_progress.sh PRANETV2_FLIP1 PRANETV2_ROT8
#    bash run_pranetv2_orient.sh summary 2>&1 | tee pranetv2_orient_summary.txt
#    DRY_RUN=1 bash run_pranetv2_orient.sh 1      # print the commands only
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
BASE="--orientation_aug 0 --fct 0 --flip_control 1 --flip_passes 1 --ema 0.999 --save_indomain 1"
VAL=()
grep -q "'--val_path'" Train_noaug.py && VAL=(--val_path "")

if [ "${1:-}" = summary ]; then
  echo "=== STEP 1 PRIMARY: plain flips at the stock cost (FLIP1) minus vanilla"
  python indomain_pick.py --compare PRANETV2_FLIP1 PRANETV2_VANILLA --n_ep 29
  echo
  echo "=== STEP 1 secondary: stock cost (FLIP1) minus three passes per step (FLIP3)"
  python indomain_pick.py --compare PRANETV2_FLIP1 PRANETV2_FLIP3 --n_ep 29
  echo
  echo "=== STEP 2 PRIMARY: eight orientations (ROT8) minus plain flips (FLIP1)"
  python indomain_pick.py --compare PRANETV2_ROT8 PRANETV2_FLIP1 --n_ep 29
  echo
  echo "=== Eight orientations (ROT8) minus vanilla"
  python indomain_pick.py --compare PRANETV2_ROT8 PRANETV2_VANILLA --n_ep 29
  echo
  echo "=== Oracle checkpoints, official eval_dice: FLIP1 vs vanilla, then ROT8 vs FLIP1"
  python seed_summary.py --seeds 1 2 3 4 5 6 --arms PRANETV2_VANILLA PRANETV2_FLIP1
  python seed_summary.py --seeds 1 2 3 4 5 6 --arms PRANETV2_FLIP1 PRANETV2_ROT8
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

echo "=== $(date '+%F %T')  PraNet-V2 plain flips and eight orientations on GPU $GPU; seeds: $SEEDS"
for seed in $SEEDS; do
  for name in PRANETV2_FLIP1 PRANETV2_ROT8; do
    if [ "$name" = PRANETV2_FLIP1 ]; then ORIENT="--orientations 3"; else ORIENT="--orientations 8"; fi
    arm="${name}_s$seed"
    if finished "$arm"; then echo "=== $arm already finished, skipped"; continue; fi
    wait_gpu
    echo "=== $(date '+%F %T')  train $arm"
    if [ "$DRY_RUN" = 1 ]; then
      echo "+ python Train_noaug.py $COMMON --seed $seed ${HOST[*]} $RECIPE $BASE $ORIENT ${VAL[@]+--val_path \"\"} --train_save ./model_pth/$arm/ 2>&1 | tee logs_$arm.txt"
    else
      python Train_noaug.py $COMMON --seed "$seed" "${HOST[@]}" $RECIPE $BASE $ORIENT ${VAL[@]+"${VAL[@]}"} \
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
done
echo "=== $(date '+%F %T')  finished on GPU $GPU; then: bash run_pranetv2_orient.sh summary"

#!/usr/bin/env bash
# =============================================================================
#  PraNet-V2 flips-only control for the three supervised views, six seeds
# =============================================================================
#  Run PRANETV2_FLIP3_s<seed>. Same recipe as the views-alone runs PRANETV2_S3_s1-6
#  (run_pranetv2_views.sh), except:
#    --fct 0 --flip_control 1   per optimizer step, three passes of 8 DIFFERENT images, each turned
#                               at random to upright / left-right / upside-down, each pass at
#                               weight 1/3. The views show ONE batch of 8 in all three orientations.
#                               Same number and size of passes per optimizer step.
#    --epoch 88                 the loop runs 1..87. The loader serves 24 images per batch, so a
#                               control epoch has a third of a views epoch's steps: 87 epochs are
#                               14,094 optimizer steps against the views' 14,007 (29 epochs).
#    --eval_every 3             29 evaluations, at the views' 29 epoch ends in steps, so picking the
#                               best epoch on the test sets has as many chances in both arms.
#    --ema 0.999                weight averaging, scored at every evaluation. It draws no random
#                               numbers and changes nothing in training.
#    --save_indomain 1          also keeps the evaluation best on Kvasir + ClinicDB.
#
#  ARM=views (recommended) also trains views alone afresh as PRANETV2_S3E_s<seed>: the views-alone
#  recipe of run_pranetv2_views.sh with this code, plus --ema 0.999 --save_indomain 1, evaluated
#  every epoch. Both arms then come from the same code and carry averaged weights and in-domain
#  checkpoints.
#
#  RULES, fixed on 2 Dec 2026 before any run:
#    Comparison  views alone minus control, seeds 1-6 paired. The views arm is PRANETV2_S3E if
#                those six runs are made (decide before any result is seen); otherwise the
#                existing PRANETV2_S3 runs (30 Nov). With S3E, old minus fresh views (S3 - S3E)
#                is reported as a drift check; it should be about zero.
#    Primary     five-set mean, averaged over the last 10 evaluations (no epoch picked), from the
#                scores the training script logs (indomain_pick.py --compare).
#                  interval above 0: the views beat random flips;
#                  interval below 0: random flips beat the views;
#                  otherwise: no difference shown at six seeds. Report the interval; claim no equivalence.
#    Secondary   reported whatever they show:
#                  - the unseen mean (ColonDB, CVC-300, ETIS) under the same rule;
#                  - the epoch picked on Kvasir + ClinicDB;
#                  - the last evaluation;
#                  - the best five-set epoch ("oracle", official eval_dice through seed_summary.py);
#                  - PolypGen on the oracle checkpoints, only with your go-ahead, as every PolypGen
#                    number so far.
#    Averaging   EMA minus raw within the same runs, same primary rule, for the control and (with
#                S3E) the views. It helps if the interval is above 0.
#
#  Each run: Train_noaug.py -> model_pth/<run>/ and logs_<run>.txt; Test_maps.py on PolypPVT.pth ->
#  result_map/<run>/; flip_gap.py -> one row in flip_gap.tsv. Six checkpoints per run, about 0.7 GB
#  (best, in-domain best, last, and the same three for the averaged weights).
#
#  Usage (about 2 h per run):
#    GPU=0 nohup bash run_pranetv2_flipcontrol.sh 1 2 3 > flipcontrol_gpu0.out 2>&1 &
#    GPU=1 nohup bash run_pranetv2_flipcontrol.sh 4 5 6 > flipcontrol_gpu1.out 2>&1 &
#    ARM=views GPU=0 nohup bash run_pranetv2_flipcontrol.sh 1 2 3 > views_fresh_gpu0.out 2>&1 &   # optional
#    ARM=views GPU=1 nohup bash run_pranetv2_flipcontrol.sh 4 5 6 > views_fresh_gpu1.out 2>&1 &   # optional
#    bash run_pranetv2_flipcontrol.sh summary 2>&1 | tee pranetv2_flipcontrol_summary.txt
#    DRY_RUN=1 bash run_pranetv2_flipcontrol.sh 1      # print the commands only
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
RECIPE="--optimizer Adam --batchsize 8 --epoch 88"
ARM="${ARM:-control}"
if [ "$ARM" = views ]; then         # views alone afresh, as run_pranetv2_views.sh plus averaging
  NAME=PRANETV2_S3E
  RECIPE="--optimizer Adam --batchsize 8 --epoch 30"
  FLAGS="--orientation_aug 0 --fct 1 --fct_sup 1 --fct_all_scales 1 --fct_loss bce --fct_sync_rng 1 --fct_weight 0 --ema 0.999 --save_indomain 1"
  CHECK=test_fct_step.py
elif [ "$ARM" = control ]; then
  NAME=PRANETV2_FLIP3
  FLAGS="--orientation_aug 0 --fct 0 --flip_control 1 --eval_every 3 --ema 0.999 --save_indomain 1"
  CHECK=test_flip_control.py
else
  echo "!! ARM must be control or views"; exit 1
fi
VAL=()
grep -q "'--val_path'" Train_noaug.py && VAL=(--val_path "")

if [ "${1:-}" = summary ]; then
  V=PRANETV2_S3
  if [ "$(grep -l '^=== training finished' logs_PRANETV2_S3E_s[1-6].txt 2>/dev/null | wc -l)" = 6 ]; then V=PRANETV2_S3E; fi
  echo "=== PRIMARY: views alone ($V) minus flips-only control (five-set mean, last 10 evaluations), and the secondary rules"
  python indomain_pick.py --compare $V PRANETV2_FLIP3 --n_ep 29
  echo
  echo "=== Weight averaging, EMA minus raw within the same runs: control"
  python indomain_pick.py --ema PRANETV2_FLIP3 --n_ep 29
  if [ "$V" = PRANETV2_S3E ]; then
    echo
    echo "=== Weight averaging, EMA minus raw within the same runs: views alone"
    python indomain_pick.py --ema PRANETV2_S3E --n_ep 29
    echo
    echo "=== Drift check: old views alone (30 Nov) minus fresh views alone; should be about zero"
    python indomain_pick.py --compare PRANETV2_S3 PRANETV2_S3E --n_ep 29
  fi
  echo
  echo "=== Oracle checkpoints, official eval_dice: control vs vanilla, then views alone vs control"
  python seed_summary.py --seeds 1 2 3 4 5 6 --arms PRANETV2_VANILLA PRANETV2_FLIP3
  python seed_summary.py --seeds 1 2 3 4 5 6 --arms PRANETV2_FLIP3 $V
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
python "$CHECK" > /dev/null || { echo "!! $CHECK failed: nothing launched"; exit 1; }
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

echo "=== $(date '+%F %T')  PraNet-V2 $ARM ($NAME) on GPU $GPU; seeds: $SEEDS"
for seed in $SEEDS; do
  arm="${NAME}_s$seed"
  if finished "$arm"; then echo "=== $arm already finished, skipped"; continue; fi
  wait_gpu
  echo "=== $(date '+%F %T')  train $arm"
  if [ "$DRY_RUN" = 1 ]; then
    echo "+ python Train_noaug.py $COMMON --seed $seed ${HOST[*]} $RECIPE $FLAGS ${VAL[@]+--val_path \"\"} --train_save ./model_pth/$arm/ 2>&1 | tee logs_$arm.txt"
  else
    python Train_noaug.py $COMMON --seed "$seed" "${HOST[@]}" $RECIPE $FLAGS ${VAL[@]+"${VAL[@]}"} \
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
echo "=== $(date '+%F %T')  finished on GPU $GPU; when both GPUs are done: bash run_pranetv2_flipcontrol.sh summary"

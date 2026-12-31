#!/usr/bin/env bash
# =============================================================================
#  Consistency-loss arms on Polyp-PVT, six seeds (DEC-29)
# =============================================================================
#  Every run is FCT exactly as the reference runs (S3FUP_s1-6, S3LMUP_s1-6) were trained, with
#  only the flags of its arm changed:
#    --multiscale 1 --drop_path 0.1 --amp 1 --train_path ./dataset/TrainDataset/ --seed N
#    --orientation_aug 0 --fct 1 --fct_sup 1 --fct_all_scales 1 --fct_loss bce
#    --fct_sync_rng 1 --grad_diag 50 --fct_up 1   + the arm's flags below
#  Checkpoint: the best five-set epoch, as the reference runs.
#
#  Groups (the first argument):
#    unweighted  the unweighted consistency (S3FUP, --fct_weit 0) above lambda 0.5:
#                S3FUP_L10 (1.0), S3FUP_L20 (2.0); S3FUP itself is 0.5. Lambda 0.25 is not run
#                (DEC-29): as lambda -> 0 the arm becomes the three views (S3), so 0.25 cannot
#                tell whether the unweighted pull was too weak (group unweighted025 if ever wanted)
#    focal       unweighted consistency with focal weighting, |p_f - p_o|^2 over its per-image mean:
#                S3FUP_FOC2, at lambda FOCAL_LAMBDA (default 0.5; set it to the best lambda of
#                the unweighted group, as DEC-29 says, before launching)
#    unweighted_high  DEC-30: the unweighted arm at lambda 4 and 8 (S3FUP_L40, S3FUP_L80)
#    fct_high    DEC-30: FCT at lambda 4 (S3LMUP_L40), so both grids reach 4
#    pair        FCT plus the pull between the two flipped views, lag-or-margin weighted:
#                S3LMUP_PAIR (--fct_pair_weight 0.5, the same weight as the pull to the upright)
#
#  Each run: Train_noaug.py -> model_pth/<run>/, logs_<run>.txt; Test_maps.py on PolypPVT.pth ->
#  result_map/<run>/; flip_gap.py -> flip_gap.tsv. Seed by seed, so a partial queue still pairs.
#  Waits for the GPU to be free (FORCE=1 skips); a finished run is skipped, so re-running resumes.
#
#  Usage (about 4.7 h per run):
#    GPU=0 nohup bash run_consistency.sh unweighted 1 2 3 > cons_unw_gpu0.out 2>&1 &
#    GPU=1 nohup bash run_consistency.sh pair 1 2 3 4 5 6 > cons_pair_gpu1.out 2>&1 &
#    bash run_consistency.sh summary unweighted      # each arm vs S3 (three views), S3FUP, S3LMUP
#    DRY_RUN=1 bash run_consistency.sh focal 1       # print the commands only
# =============================================================================
set -u -o pipefail
cd "$(dirname "$0")"
GPU="${GPU:-0}"; FORCE="${FORCE:-0}"; DRY_RUN="${DRY_RUN:-0}"
SETS="CVC-300 CVC-ClinicDB Kvasir CVC-ColonDB ETIS-LaribPolypDB"
COMMON="--multiscale 1 --drop_path 0.1 --amp 1 --train_path ./dataset/TrainDataset/"
FCT="--orientation_aug 0 --fct 1 --fct_sup 1 --fct_all_scales 1 --fct_loss bce --fct_sync_rng 1 --grad_diag 50 --fct_up 1"

arms() {   # group -> lines "RUN|flags"
  case "$1" in
    unweighted) printf '%s\n' "S3FUP_L10|--fct_weit 0 --fct_weight 1.0" "S3FUP_L20|--fct_weit 0 --fct_weight 2.0" ;;
    unweighted025) printf '%s\n' "S3FUP_L025|--fct_weit 0 --fct_weight 0.25" ;;   # dropped by DEC-29, kept for the record
    unweighted_high) printf '%s\n' "S3FUP_L40|--fct_weit 0 --fct_weight 4.0" "S3FUP_L80|--fct_weit 0 --fct_weight 8.0" ;;   # DEC-30
    unweighted16) printf '%s\n' "S3FUP_L160|--fct_weit 0 --fct_weight 16.0" ;;   # DEC-43
    unweighted32) printf '%s\n' "S3FUP_L320|--fct_weit 0 --fct_weight 32.0" ;;   # DEC-43
    fct_high)   printf '%s\n' "S3LMUP_L40|--fct_weit 8 --fct_weight 4.0" ;;   # DEC-30: FCT's grid extended to 4
    focal)      printf '%s\n' "S3FUP_FOC2|--fct_weit 0 --fct_weight ${FOCAL_LAMBDA:-0.5} --fct_focal 2" ;;
    pair)       printf '%s\n' "S3LMUP_PAIR|--fct_weit 8 --fct_weight 0.5 --fct_pair_weight 0.5" ;;
    *) echo "unknown group: $1 (unweighted | focal | pair | unweighted025 | unweighted_high | unweighted16 | unweighted32 | fct_high)" >&2; exit 1 ;;
  esac
}

if [ "${1:-}" = summary ]; then
  for line in $(arms "${2:?summary needs a group}" | cut -d'|' -f1); do
    for ref in S3 S3FUP S3FUP_L20 S3LMUP; do
      echo "=== $ref -> $line"
      python seed_summary.py --seeds 1 2 3 4 5 6 --arms "$ref" "$line"
    done
  done
  exit 0
fi
GROUP="${1:?usage: bash run_consistency.sh unweighted|focal|pair <seeds>}"; shift
arms "$GROUP" > /dev/null || exit 1
SEEDS="${*:-1 2 3 4 5 6}"

if [ -d ./dataset/TestDataset/test ]; then echo "!! ./dataset/TestDataset/test exists; move it away first"; exit 1; fi
n=$(ls ./dataset/TrainDataset/images/ 2>/dev/null | wc -l)
if [ "$n" != 1288 ]; then echo "!! dataset/TrainDataset/images has $n files, expected 1288"; exit 1; fi
python test_fct_step.py > /dev/null || { echo "!! test_fct_step.py failed: nothing launched"; exit 1; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU"

finished() {
  grep -q "^=== training finished" "logs_$1.txt" 2>/dev/null || return 1
  local s n m
  for s in $SETS; do
    n=$(ls "./dataset/TestDataset/$s/masks/" 2>/dev/null | wc -l)
    m=$(ls "./result_map/$1/$s/" 2>/dev/null | wc -l)
    [ "$n" -gt 0 ] && [ "$m" -eq "$n" ] || return 1
  done
}
wait_gpu() {
  [ "$FORCE" = 1 ] || [ "$DRY_RUN" = 1 ] && return 0
  while [ -n "$(nvidia-smi --id="$GPU" --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]; do
    echo "=== $(date '+%F %T')  GPU $GPU busy, waiting"; sleep 600
  done
}
run() { echo "+ $*"; [ "$DRY_RUN" = 1 ] || "$@" < /dev/null; }   # stdin: not the arm list being read

echo "=== $(date '+%F %T')  $GROUP on GPU $GPU; seeds: $SEEDS"
for seed in $SEEDS; do
  while IFS='|' read -r name flags; do
    arm="${name}_s$seed"
    if finished "$arm"; then echo "=== $arm already finished, skipped"; continue; fi
    wait_gpu
    echo "=== $(date '+%F %T')  train $arm ($flags)"
    if [ "$DRY_RUN" = 1 ]; then
      echo "+ python Train_noaug.py $COMMON --seed $seed $FCT $flags --train_save ./model_pth/$arm/ 2>&1 | tee logs_$arm.txt"
    else
      python Train_noaug.py $COMMON --seed "$seed" $FCT $flags --train_save "./model_pth/$arm/" < /dev/null 2>&1 | tee "logs_$arm.txt"
      grep -q "^=== training finished" "logs_$arm.txt" || { echo "!! $arm did not finish; moving on"; continue; }
    fi
    run python Test_maps.py --pth_path "./model_pth/$arm/PolypPVT.pth" --save_root "./result_map/$arm" \
      || { echo "!! maps for $arm failed"; continue; }
    run python flip_gap.py --pth_path "./model_pth/$arm/PolypPVT.pth" --out flip_gap.tsv
    echo "=== $(date '+%F %T')  done $arm"
  done < <(arms "$GROUP")
done
echo "=== $(date '+%F %T')  $GROUP finished on GPU $GPU; then: bash run_consistency.sh summary $GROUP"

#!/usr/bin/env bash
# =============================================================================
#  Multi-seed comparison: vanilla Polyp-PVT vs S3SIG (FCT v2, weight mode 6)
# =============================================================================
#  For each seed it trains vanilla, then S3SIG (run_1288.sh stages "vanilla" and
#  "s3sig", unchanged recipes), so a loop that stops early still leaves matched
#  pairs. At the end every seed run is scored with eval_dice.py and summarised
#  by seed_summary.py.
#
#  Default seeds 2-6: five seeds S3SIG was not chosen on. S3SIG became the
#  candidate because of its seed-1 result, so counting seed 1 would bias its
#  mean upward; seed_summary.py shows seed 1 separately.
#
#  Re-running the same command skips every run whose log reached the last
#  epoch and whose test maps are all there, so an interrupted loop resumes
#  where it stopped. A run that crashes is not scored (run_1288.sh uses
#  pipefail) and the loop goes on to the next one.
#
#  About 6.9 h per seed (vanilla ~2.5 h, S3SIG ~4.2 h, plus inference), so
#  ~35 h for five seeds. Start it detached so a dropped SSH session does not
#  kill it:
#      nohup bash run_seeds.sh > seeds.out 2>&1 &
#      tail -f seeds.out
#
#  Usage: bash run_seeds.sh              # seeds 2 3 4 5 6
#         bash run_seeds.sh 2 3 4        # other seeds
#
#  Other arms: ARMS lists run_1288.sh stages (default "vanilla s3sig"). Runs that
#  already finished are skipped, so this trains only S3LM on seeds 1-6 and then
#  compares it with vanilla:
#      ARMS="vanilla s3lm" nohup bash run_seeds.sh 1 2 3 4 5 6 > seeds_s3lm.out 2>&1 &
#  and S3LM against S3SIG, seed by seed:
#      python seed_summary.py --seeds 1 2 3 4 5 6 --arms S3SIG S3LM
#
#  The sweep of lag-or-margin's factor a (S3LMUP itself is a = 2) on the same seeds, about
#  5.5 h per run, then the comparison across a:
#      ARMS="s3lmup_a05 s3lmup_a10 s3lmup_a15" nohup bash run_seeds.sh 1 2 3 4 5 6 > seeds_sweep.out 2>&1 &
#      python sweep_summary.py
#
#  FCT on the two other models (bash setup_hosts.sh once first), each scored against
#  its own vanilla on the same seeds, for example ASGNet with its seeds split over two
#  GPUs, then all six scored together:
#      CUDA_VISIBLE_DEVICES=0 ARMS="asgnet_vanilla asgnet_s3lmup" bash run_seeds.sh 1 2 3 2>&1 | tee seeds_asgnet_a.out
#      CUDA_VISIBLE_DEVICES=1 ARMS="asgnet_vanilla asgnet_s3lmup" bash run_seeds.sh 4 5 6 2>&1 | tee seeds_asgnet_b.out
#      python seed_summary.py --seeds 1 2 3 4 5 6 --arms ASGNET_VANILLA ASGNET_S3LMUP
#  The compute control: vanilla trained three times as long (about 6.5 h a run), then FCT
#  against it and it against vanilla:
#      CUDA_VISIBLE_DEVICES=0 ARMS="vanilla_3x" bash run_seeds.sh 1 2 3 2>&1 | tee seeds_3x_a.out
#      CUDA_VISIBLE_DEVICES=1 ARMS="vanilla_3x" bash run_seeds.sh 4 5 6 2>&1 | tee seeds_3x_b.out
#      python seed_summary.py --seeds 1 2 3 4 5 6 --arms PVT_VANILLA_3X S3LMUP
#      python seed_summary.py --seeds 1 2 3 4 5 6 --arms PVT_VANILLA PVT_VANILLA_3X
#  and SAM2-UNet the same way:
#      CUDA_VISIBLE_DEVICES=0 ARMS="sam2unet_vanilla sam2unet_s3lmup" bash run_seeds.sh 1 2 3 2>&1 | tee seeds_sam2unet_a.out
#      CUDA_VISIBLE_DEVICES=1 ARMS="sam2unet_vanilla sam2unet_s3lmup" bash run_seeds.sh 4 5 6 2>&1 | tee seeds_sam2unet_b.out
#      python seed_summary.py --seeds 1 2 3 4 5 6 --arms SAM2UNET_VANILLA SAM2UNET_S3LMUP
# =============================================================================
set -u -o pipefail
SEEDS="${*:-2 3 4 5 6}"
ARMS="${ARMS:-vanilla s3sig}"
SETS="CVC-300 CVC-ClinicDB Kvasir CVC-ColonDB ETIS-LaribPolypDB"

run_name() {   # run_1288.sh stage -> run name without the seed suffix
  case "$1" in
    vanilla)     echo PVT_VANILLA ;;
    vanilla_aug) echo PVT_VANILLA_AUG ;;
    vanilla_3x)  echo PVT_VANILLA_3X ;;
    vanilla_3x_flip) echo PVT_VANILLA_3X_FLIP16 ;;
    *)           echo "${1^^}" ;;
  esac
}

vanilla_of() {   # run_1288.sh stage -> the vanilla run it is scored against
  case "$1" in
    pranetv2_*) echo PRANETV2_VANILLA ;;
    asgnet_*)   echo ASGNET_VANILLA ;;
    sam2unet_*) echo SAM2UNET_VANILLA ;;
    hgm_*)      echo HGM_VANILLA ;;
    *)          echo PVT_VANILLA ;;
  esac
}

finished() {   # run name: training reached the last epoch and every test map exists
  grep -q -e "Epoch \[099/100\], Step \[0081/0081\]" -e "^=== training finished" \
    "logs_$1.txt" 2>/dev/null || return 1
  local s n m
  for s in $SETS; do
    n=$(ls "./dataset/TestDataset/$s/masks/" 2>/dev/null | wc -l)
    m=$(ls "./result_map/$1/$s/" 2>/dev/null | wc -l)
    [ "$n" -gt 0 ] && [ "$m" -eq "$n" ] || return 1
  done
}

for seed in $SEEDS; do
  for stage in $ARMS; do
    run="$(run_name "$stage")_s$seed"
    if finished "$run"; then
      echo "=== $run already finished, skipped"
      continue
    fi
    echo "=== $(date '+%F %T')  $run"
    SEED=$seed bash run_1288.sh "$stage" || echo "!! $run failed (see logs_$run.txt); moving on"
  done
done

echo "=== $(date '+%F %T')  all seeds done; scoring"
for stage in $ARMS; do
  case "$stage" in vanilla|*_vanilla) continue ;; esac
  python seed_summary.py --seeds $SEEDS --arms "$(vanilla_of "$stage")" "$(run_name "$stage")"
done

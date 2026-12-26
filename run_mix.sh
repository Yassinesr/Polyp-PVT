#!/usr/bin/env bash
# DEC-39: training on 25, 50 and 75% upside-down images. Polyp-PVT seeds 1-3, PraNet-V2 seeds 1-6.
#   CUDA_VISIBLE_DEVICES=0 bash run_mix.sh a      # PraNet-V2, then one Polyp-PVT run (about 19 h)
#   CUDA_VISIBLE_DEVICES=1 bash run_mix.sh b      # the other eight Polyp-PVT runs    (about 20 h)
#   bash run_mix.sh status
#   CUDA_VISIBLE_DEVICES=0 bash run_mix.sh finish # once all 27 are done: probe, merge, push rows and logs
# Finished runs are skipped, so the same command resumes after a stop.
set -u -o pipefail
arm()  { [ "$1" = vanilla_mix ] && echo "PVT_VANILLA_MIX$2_s$3" || echo "PRANETV2_VANILLA_MIX$2_s$3"; }
done_() { [ -f "model_pth/$1/PolypPVT.pth" ] && [ -f "model_pth/$1/last.pth" ] && grep -q "=== training finished" "logs_$1.txt" 2>/dev/null; }
A=""; for s in 1 2 3 4 5 6; do for m in 50 25 75; do A="$A pranetv2_mix:$m:$s"; done; done; A="$A vanilla_mix:75:3"
B=""; for s in 1 2 3; do for m in 50 25 75; do [ "$m:$s" = 75:3 ] || B="$B vanilla_mix:$m:$s"; done; done
if [ "${1:-}" = status ] || [ "${1:-}" = finish ]; then
  n=0; for j in $A $B; do IFS=: read -r t m s <<< "$j"; a=$(arm $t $m $s); if done_ "$a"; then n=$((n+1)); else echo "missing $a"; fi; done
  echo "MIX RUNS FINISHED: $n of 27"
  [ "$1" = finish ] || exit 0
  [ "$n" = 27 ] || { echo "!! not all runs are finished; nothing probed"; exit 1; }
  if [ ! -f mix_pvt.tsv ]; then python mix_probe.py --arms PVT_VANILLA:6 PVT_VANILLA_MIX25:3 PVT_VANILLA_MIX50:3 PVT_VANILLA_MIX75:3 PVT_VANILLA_MIRROR:3 --out mix_pvt.tsv || exit 1; fi
  if [ ! -f mix_pn2.tsv ]; then python mix_probe.py --host pranetv2 --host_root "${PRANETV2_ROOT:-../PraNet-V2/binary_seg}" --arms PRANETV2_VANILLA:6 PRANETV2_VANILLA_MIX25:6 PRANETV2_VANILLA_MIX50:6 PRANETV2_VANILLA_MIX75:6 PRANETV2_VANILLA_MIRROR:3 --out mix_pn2.tsv || exit 1; fi
  { cat mix_pvt.tsv; tail -n +2 mix_pn2.tsv; } > mix.tsv; r=$(wc -l < mix.tsv)
  [ "$r" -ge 57457 ] && [ $(( (r - 1) % 798 )) = 0 ] || { echo "!! mix.tsv has $r lines, expected at least 57457; not pushed"; exit 1; }
  w=$(mktemp -d)/push; git fetch origin main && GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach "$w" origin/main || exit 1
  cp mix.tsv "$w/evidence/tables/"; cp logs_PVT_VANILLA_MIX*_s?.txt logs_PRANETV2_VANILLA_MIX*_s?.txt "$w/evidence/logs/"
  ( cd "$w" && git add -f evidence/tables/mix.tsv evidence/logs/logs_*_MIX*_s?.txt && git commit -q -m "DEC-39 rows and logs: training on 25, 50 and 75% upside-down images" && git push origin HEAD:main ) \
    && echo "PUSHED ($r lines)" || echo "!! the push failed; the rows are safe in mix.tsv"
  git worktree remove --force "$w"; exit 0
fi
case "${1:-}" in a) Q=$A ;; b) Q=$B ;; *) echo "usage: run_mix.sh a|b|status|finish"; exit 1 ;; esac
[ "$(ls dataset_mirror/TrainDataset/images 2>/dev/null | wc -l)" = 1288 ] || python make_mirror_dataset.py || exit 1
for j in $Q; do
  IFS=: read -r t m s <<< "$j"; a=$(arm $t $m $s)
  if done_ "$a"; then echo "=== skip $a, finished"; continue; fi
  MIX=$m SEED=$s bash run_1288.sh "$t" || echo "!! FAILED $a"
  done_ "$a" || { echo "!! STOPPED: $a did not finish; send the last 20 lines of logs_$a.txt"; exit 1; }
done
echo "QUEUE $1 FINISHED"

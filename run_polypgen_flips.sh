#!/usr/bin/env bash
# DEC-42: flips against FCT on PolypGen, Dice and orientation index. No training. Finished parts are skipped, so the same command resumes.
#   CUDA_VISIBLE_DEVICES=0 bash run_polypgen_flips.sh
set -u -o pipefail
OTHER=../Polyp-PVT; O=polypgen_flips; D=dataset/PolypGen; mkdir -p $O/maps
PG="PolypGen_C1 PolypGen_C2 PolypGen_C3 PolypGen_C4 PolypGen_C5 PolypGen_C6"
PN="--host pranetv2 --host_root ${PRANETV2_ROOT:-../PraNet-V2/binary_seg}"
die() { echo "!! $*"; exit 1; }
host() { case "$1" in PRANETV2_*) echo "$PN" ;; esac; }
full() { local s; for s in $PG; do [ "$(ls "$1/$s" 2>/dev/null | wc -l)" = "$(ls "$D/$s/masks" | wc -l)" ] || return 1; done; }
link() { local s; mkdir -p "$O/maps/$1"; for s in $PG; do ln -sfn "$(realpath "$2/$s")" "$O/maps/$1/$s"; done; }
maps() {    # use the run's complete maps if a folder has them, else predict them here
  local run=$1 r c=""
  for r in "result_map/$run" "$OTHER/result_map/$run"; do full "$r" && { link "$run" "$r"; return; }; done
  for r in "model_pth/$run" "$OTHER/model_pth/$run"; do [ -f "$r/PolypPVT.pth" ] && c="$r/PolypPVT.pth"; done
  [ -n "$c" ] || die "no checkpoint for $run"
  echo "=== $(date '+%F %T') predict $run"; python Test_maps.py --pth_path "$c" --data_root $D --sets $PG --save_root "result_map/$run" $(host "$run") || die "maps of $run failed"
  full "result_map/$run" || die "maps of $run are incomplete"; link "$run" "result_map/$run"
}
score() {   # flips, FCT
  local f=$O/final_polypgen_$2_vs_$1.txt; [ -s "$f" ] && return
  python seed_summary.py --seeds 1 2 3 4 5 6 --arms "$1" "$2" --result_root $O/maps --gt_root $D --sets $PG --pooled > "$f.tmp" || die "scoring $1 and $2 failed"; mv "$f.tmp" "$f"; echo "scored $2 against $1"
}
[ -d $D/PolypGen_C1/masks ] || die "$D is missing"
PVT="PVT_VANILLA PVT_FLIP1 PVT_FLIP3X S3 S3FUP_L80"; P2="PRANETV2_VANILLA PRANETV2_FLIP1 PRANETV2_FLIP3 PRANETV2_S3 PRANETV2_S3FUP_L320"
for s in 1 2 3 4 5 6; do for a in PVT_FLIP1 PVT_FLIP3X S3FUP_L80 PRANETV2_FLIP1 PRANETV2_FLIP3 PRANETV2_S3FUP_L320; do maps "${a}_s$s"; done; done
for a in PVT_FLIP1 PVT_FLIP3X; do score $a S3FUP_L80; done; for a in PRANETV2_FLIP1 PRANETV2_FLIP3; do score $a PRANETV2_S3FUP_L320; done
for a in $PVT $P2; do      # one arm at a time: a stop loses one arm at most
  [ -s $O/index_$a.tsv ] && continue; rm -f $O/index_$a.part
  python mix_probe.py $(host $a) --best_only 1 --test_path ./$D/ --sets $PG --arms $a:6 --out $O/index_$a.part || die "index of $a failed"; mv $O/index_$a.part $O/index_$a.tsv
done
( head -1 $O/index_PVT_VANILLA.tsv; for a in $PVT $P2; do tail -n +2 $O/index_$a.tsv; done ) > $O/polypgen_index.tsv
[ "$(wc -l < $O/polypgen_index.tsv)" = "${ROWS:-84661}" ] || die "polypgen_index.tsv has $(wc -l < $O/polypgen_index.tsv) lines, expected ${ROWS:-84661}"
w=$(mktemp -d)/push; git fetch origin main && GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach "$w" origin/main || die "no connection to GitHub; everything is saved, run the same command again"
cp $O/final_polypgen_*.txt "$w/evidence/runs/"; cp $O/polypgen_index.tsv "$w/evidence/tables/"
( cd "$w" && git add -f evidence && { git diff --cached --quiet || git commit -q -m "DEC-42: flips against FCT on PolypGen, Dice and orientation index"; } && git push origin HEAD:main ) && echo PUSHED || echo "!! the push failed; everything is saved, run the same command again"
git worktree remove --force "$w"

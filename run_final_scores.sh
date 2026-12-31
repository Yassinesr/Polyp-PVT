#!/usr/bin/env bash
# DEC-41: final scores for the paper, no training. Finished parts are skipped, so the same command resumes after a stop.
#   CUDA_VISIBLE_DEVICES=0 bash run_final_scores.sh
# Checkpoints and maps are looked for here and in ../Polyp-PVT; new maps are written here.
set -u -o pipefail
OTHER=../Polyp-PVT; O=final_scores; mkdir -p $O/maps
FIVE="CVC-300 CVC-ClinicDB Kvasir CVC-ColonDB ETIS-LaribPolypDB"; PG="PolypGen_C1 PolypGen_C2 PolypGen_C3 PolypGen_C4 PolypGen_C5 PolypGen_C6"
PN="--host pranetv2 --host_root ${PRANETV2_ROOT:-../PraNet-V2/binary_seg}"
die() { echo "!! $*"; exit 1; }
host() { case "$1" in PRANETV2_*) echo "$PN" ;; esac; }
full() { local r=$1 d=$2 s; shift 2; for s in "$@"; do [ "$(ls "$r/$s" 2>/dev/null | wc -l)" = "$(ls "$d/$s/masks" | wc -l)" ] || return 1; done; }
maps() {    # run, data root, sets: link the run's maps under $O/maps, predicting them first if no folder has them all
  local run=$1 d=$2 r c; shift 2
  for r in "result_map/$run" "$OTHER/result_map/$run"; do full "$r" "$d" "$@" && { link "$run" "$r" "$@"; return; }; done
  for r in "model_pth/$run" "$OTHER/model_pth/$run"; do [ -f "$r/PolypPVT.pth" ] && c="$r/PolypPVT.pth"; done
  [ -n "${c:-}" ] || die "no checkpoint for $run"
  echo "=== $(date '+%F %T') predict $run"; python Test_maps.py --pth_path "$c" --data_root "$d" --sets "$@" --save_root "result_map/$run" $(host "$run") || die "maps of $run failed"
  full "result_map/$run" "$d" "$@" || die "maps of $run are incomplete"; link "$run" "result_map/$run" "$@"
}
link() { local run=$1 r=$2 s; shift 2; mkdir -p "$O/maps/$run"; for s in "$@"; do ln -sfn "$(realpath "$r/$s")" "$O/maps/$run/$s"; done; }
score() {   # output file, A, B, then seed_summary flags
  local f=$O/$1 a=$2 b=$3; shift 3; [ -s "$f" ] && return
  python seed_summary.py --seeds 1 2 3 4 5 6 --arms "$a" "$b" --result_root "$O/maps" "$@" > "$f.tmp" || die "scoring $a and $b failed"; mv "$f.tmp" "$f"; echo "scored $b against $a"
}
[ -d dataset/PolypGen/PolypGen_C1/masks ] || die "dataset/PolypGen is missing"
PVT="PVT_VANILLA PVT_FLIP1 PVT_FLIP3X S3"; PN2="PRANETV2_VANILLA PRANETV2_FLIP1 PRANETV2_FLIP3 PRANETV2_S3 PRANETV2_S3FUP_L80"
for s in 1 2 3 4 5 6; do for a in $PVT S3FUP_L80 $PN2 PRANETV2_S3FUP_L320; do maps "${a}_s$s" dataset/TestDataset $FIVE; done
  for a in PRANETV2_VANILLA PRANETV2_S3FUP_L320; do maps "${a}_s$s" dataset/PolypGen $PG; done; done
for a in $PVT; do score "five_S3FUP_L80_vs_$a.txt" "$a" S3FUP_L80; done
for a in $PN2; do score "five_PRANETV2_S3FUP_L320_vs_$a.txt" "$a" PRANETV2_S3FUP_L320; done
score polypgen_PRANETV2_S3FUP_L320_vs_PRANETV2_VANILLA.txt PRANETV2_VANILLA PRANETV2_S3FUP_L320 --gt_root dataset/PolypGen --sets $PG --pooled
for s in 1 2 3 4 5 6; do [ -e "model_pth/PRANETV2_FLIP3_s$s" ] || ln -s "$(realpath $OTHER/model_pth/PRANETV2_FLIP3_s$s)" "model_pth/PRANETV2_FLIP3_s$s"; done
for a in PVT_FLIP3X PRANETV2_FLIP3 PRANETV2_S3FUP_L320; do      # systematic bias, as DEC-35 and DEC-38
  [ -s $O/pairs_$a.tsv ] && continue; rm -f $O/cause_$a.tsv
  python cause_probe.py $(host $a) --arm $a --seeds 1 2 3 4 5 6 --out $O/cause_$a.tsv --masks $O/masks || die "bias probe of $a failed"
  python cause_probe.py --pairs $O/masks/$a.npz --out $O/pairs_$a.tmp || die "pairs of $a failed"; mv $O/pairs_$a.tmp $O/pairs_$a.tsv
done
if [ ! -s $O/orient_gap_final.tsv ]; then
  python orient_gap.py $PN --pth_path $(for s in 1 2 3 4 5 6; do echo model_pth/PRANETV2_S3FUP_L320_s$s/PolypPVT.pth; done) --out $O/orient.tmp || die "orientation probe failed"; mv $O/orient.tmp $O/orient_gap_final.tsv; fi
( head -1 $O/cause_PVT_FLIP3X.tsv; for a in PVT_FLIP3X PRANETV2_FLIP3 PRANETV2_S3FUP_L320; do tail -n +2 $O/cause_$a.tsv; done ) > $O/cause_final.tsv
( head -1 $O/pairs_PVT_FLIP3X.tsv; for a in PVT_FLIP3X PRANETV2_FLIP3 PRANETV2_S3FUP_L320; do tail -n +2 $O/pairs_$a.tsv; done ) > $O/cause_pairs_final.tsv
[ "$(wc -l < $O/cause_final.tsv)" = 14365 ] || die "cause_final.tsv has $(wc -l < $O/cause_final.tsv) lines, expected 14365"
w=$(mktemp -d)/push; git fetch origin main && GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach "$w" origin/main || die "no connection to GitHub; everything is saved, run the same command again"
mkdir -p "$w/evidence/runs/final_scores"; cp $O/five_*.txt $O/polypgen_*.txt "$w/evidence/runs/final_scores/"; cp $O/cause_final.tsv $O/cause_pairs_final.tsv $O/orient_gap_final.tsv "$w/evidence/tables/"
( cd "$w" && git add -f evidence && { git diff --cached --quiet || git commit -q -m "DEC-41: final scores, PraNet-V2's FCT at lambda 32 and equal-cost flips"; } && git push origin HEAD:main ) && echo PUSHED || echo "!! the push failed; everything is saved, run the same command again"
git worktree remove --force "$w"

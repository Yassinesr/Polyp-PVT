#!/usr/bin/env bash
# DEC-43: Polyp-PVT's consistency strength, chosen on the 162 held-out validation images. No training.
#   CUDA_VISIBLE_DEVICES=1 bash run_lambda_pvt.sh        # lambda 0.5 to 8, trained earlier, six seeds
#   CUDA_VISIBLE_DEVICES=1 bash run_lambda_pvt.sh 32     # lambda 32 alone, or 16, or top for both; after run_consistency.sh unweighted32 / unweighted16, seeds 1-3
set -u -o pipefail
v=dataset/ValidationDataset; m=$v/masks; [ -d $m ] || m=$v/gt; T=lambda_pvt_val.tsv
die() { echo "!! $*"; exit 1; }
[ "$(ls $v/images 2>/dev/null | wc -l)" = 162 ] && [ "$(ls $m 2>/dev/null | wc -l)" = 162 ] || die "$v must hold 162 images and their masks"
mkdir -p ceiling_valset/ValidationDataset; ln -sfn "$(realpath $v/images)" ceiling_valset/ValidationDataset/images; ln -sfn "$(realpath $m)" ceiling_valset/ValidationDataset/masks
FILES=""; L=""
probe() { local o=$1 a=$2; shift 2; FILES="$FILES $o"; [ -s "$o" ] && return; rm -f "$o.part"; python mix_probe.py "$@" --arms $a --out "$o.part" || die "the probe failed; send the last 20 lines"; mv "$o.part" "$o"; }
VAL="--test_path ./ceiling_valset/ --sets ValidationDataset"
case "${1:-}" in "") probe $T "S3FUP:6 S3FUP_L10:6 S3FUP_L20:6 S3FUP_L40:6 S3FUP_L80:6" $VAL ;; 16) W=16 ;; 32) W=32 ;; top) W="16 32" ;; *) die "usage: bash run_lambda_pvt.sh [16 | 32 | top]" ;; esac
for l in ${W:-}; do a=S3FUP_L${l}0
  for s in 1 2 3; do grep -q "^=== training finished" logs_${a}_s$s.txt 2>/dev/null && [ -f model_pth/${a}_s$s/last.pth ] || die "${a}_s$s is not finished"; L="$L logs_${a}_s$s.txt"; done; done
for l in ${W:-}; do probe lambda_pvt_val_$l.tsv S3FUP_L${l}0:3 $VAL; probe lambda_pvt_test_$l.tsv S3FUP_L${l}0:3; done
w=$(mktemp -d)/push; git fetch origin main && GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach "$w" origin/main || die "no connection to GitHub; the rows are saved, run the same command again"
cp $FILES "$w/evidence/tables/"; [ -z "$L" ] || cp $L "$w/evidence/logs/"
( cd "$w" && git add -f evidence && { git diff --cached --quiet || git commit -q -m "DEC-43: Polyp-PVT's lambda on the validation images (${1:-0.5 to 8})"; } && git push origin HEAD:main ) && echo PUSHED || echo "!! the push failed; the rows are saved, run the same command again"
git worktree remove --force "$w"

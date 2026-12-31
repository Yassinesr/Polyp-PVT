#!/usr/bin/env bash
# DEC-43: Polyp-PVT's consistency strength, chosen on the 162 held-out validation images. No training.
#   CUDA_VISIBLE_DEVICES=1 bash run_lambda_pvt.sh
set -u -o pipefail
v=dataset/ValidationDataset; m=$v/masks; [ -d $m ] || m=$v/gt; T=lambda_pvt_val.tsv
die() { echo "!! $*"; exit 1; }
[ "$(ls $v/images 2>/dev/null | wc -l)" = 162 ] && [ "$(ls $m 2>/dev/null | wc -l)" = 162 ] || die "$v must hold 162 images and their masks"
mkdir -p ceiling_valset/ValidationDataset; ln -sfn "$(realpath $v/images)" ceiling_valset/ValidationDataset/images; ln -sfn "$(realpath $m)" ceiling_valset/ValidationDataset/masks
if [ ! -s $T ]; then rm -f $T.part
  python mix_probe.py --test_path ./ceiling_valset/ --sets ValidationDataset --arms S3FUP:6 S3FUP_L10:6 S3FUP_L20:6 S3FUP_L40:6 S3FUP_L80:6 --out $T.part || die "the probe failed; send the last 20 lines"
  mv $T.part $T; fi
w=$(mktemp -d)/push; git fetch origin main && GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach "$w" origin/main || die "no connection to GitHub; the rows are saved, run the same command again"
cp $T "$w/evidence/tables/"
( cd "$w" && git add -f evidence/tables/$T && { git diff --cached --quiet || git commit -q -m "DEC-43: Polyp-PVT's lambda on the validation images"; } && git push origin HEAD:main ) && echo PUSHED || echo "!! the push failed; the rows are saved, run the same command again"
git worktree remove --force "$w"

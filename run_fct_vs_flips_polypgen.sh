#!/usr/bin/env bash
# =============================================================================
#  PolypGen: FCT against plain flips, PraNet-V2 and Polyp-PVT (inference only, minutes of GPU time)
# =============================================================================
#  Scores the oracle checkpoints (PolypPVT.pth: each run's best five-set epoch; PolypGen never
#  used to pick) of the plain-flip arms PRANETV2_FLIP1 (stock cost) and PRANETV2_FLIP3 (three passes
#  per step) on PolypGen's six centres, then compares FCT (PRANETV2_S3LMUP, already scored) with them.
#  Runs only with your go-ahead for PolypGen.
#
#  RULES, fixed on 4 Dec 2026, before any PolypGen score of FLIP1 or FLIP3:
#    Primary    FCT - PRANETV2_FLIP1 (plain flips at the stock cost, the baseline a reviewer would
#               ask for), PolypGen pooled over the six centres (every image counted once), seeds
#               1-6 paired, 95% t interval (seed_summary.py). Interval above 0: FCT beats plain flips
#               on unseen centres (PraNet-V2). Below 0: plain flips beat FCT. Otherwise: no
#               difference shown at six seeds.
#    Secondary  reported whatever they show: FCT - PRANETV2_FLIP3 (matched compute); each centre;
#               FLIP1 and FLIP3 against vanilla.
#    Rule       a network gets an FCT claim only if its own pre-registered FCT test is above 0. Every
#               test is reported. A PolypGen test supports a claim about unseen centres only.
#
#  ADDED 5 Dec 2026, before any PolypGen score of PVT_FLIP1:
#    Polyp-PVT  FCT (S3LMUP, already scored) - PVT_FLIP1 (plain flips), PolypGen pooled, oracle
#               checkpoints, seeds 1-6 paired, 95% t interval. Interval above 0: FCT beats plain flips
#               on unseen centres (Polyp-PVT). Secondary: each centre; PVT_FLIP1 against vanilla.
#
#  Usage:  bash run_fct_vs_flips_polypgen.sh 2>&1 | tee fct_vs_flips_polypgen.txt
# =============================================================================
set -u -o pipefail
cd "$(dirname "$0")"
GT=./dataset/PolypGen
SETS="PolypGen_C1 PolypGen_C2 PolypGen_C3 PolypGen_C4 PolypGen_C5 PolypGen_C6"
for s in $SETS; do
  [ -d "$GT/$s/masks" ] || { echo "!! $GT/$s is missing: run prep_polypgen.py first"; exit 1; }
done
# maps for the flip arms (and their vanilla comparisons) through the usual PolypGen script
ARMS="PRANETV2_FLIP1 PRANETV2_FLIP3 PVT_FLIP1" bash run_polypgen.sh
echo
echo "=== PRIMARY: FCT (PRANETV2_S3LMUP) minus plain flips at the stock cost (PRANETV2_FLIP1), PolypGen"
python seed_summary.py --seeds 1 2 3 4 5 6 --arms PRANETV2_FLIP1 PRANETV2_S3LMUP --gt_root "$GT" --sets $SETS --pooled
echo
echo "=== Secondary: FCT minus random flips at matched compute (PRANETV2_FLIP3), PolypGen"
python seed_summary.py --seeds 1 2 3 4 5 6 --arms PRANETV2_FLIP3 PRANETV2_S3LMUP --gt_root "$GT" --sets $SETS --pooled
echo
echo "=== Polyp-PVT: FCT (S3LMUP) minus plain flips (PVT_FLIP1), PolypGen"
python seed_summary.py --seeds 1 2 3 4 5 6 --arms PVT_FLIP1 S3LMUP --gt_root "$GT" --sets $SETS --pooled

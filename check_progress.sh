#!/usr/bin/env bash
# Progress of training runs: bash check_progress.sh [ARM ...]  (default: PRANETV2_FLIP1 PRANETV2_ROT8)
ARMS="${*:-PRANETV2_FLIP1 PRANETV2_ROT8}"
for a in $ARMS; do
  for s in 1 2 3 4 5 6; do
    f=logs_${a}_s$s.txt
    if [ ! -f "$f" ]; then printf '%-16s s%s  not started\n' $a $s; continue; fi
    if grep -q "^=== training finished" "$f"; then st="finished"
    else st=$(grep -o "Epoch \[[0-9]*/[0-9]*\]" "$f" | tail -1); fi
    m=$(grep "^mean:" "$f" | tail -1 | awk '{printf "%.4f", $2}')
    e=$(grep "^EMA mean:" "$f" | tail -1 | awk '{printf "%.4f", $3}')
    b=$(grep -E "^#+ best" "$f" | tail -1 | awk '{printf "%.4f", $NF}')
    t=$(grep -oE "^20[0-9]{2}-[0-9-]+ [0-9:]+" "$f" | tail -1)
    printf '%-16s s%s  %-18s last mean %-7s EMA %-7s best %-7s (%s)\n' $a $s "$st" "${m:--}" "${e:--}" "${b:--}" "${t:--}"
  done
done
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null

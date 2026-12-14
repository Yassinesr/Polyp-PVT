#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# Preview only: DRY_RUN=1 bash run_binary_attention_suite.sh
source ./_tools/eloc_preview.sh || exit 2
root="${1:-runs/binary_attention_s1}"
eloc_preview 1 modes global,spatial gpus 0,1 output "$root" || exit 2
mkdir -p "$root"
bash run_binary_attention.sh global 0 "$root" > "$root/global.log" 2>&1 &
p0=$!
bash run_binary_attention.sh spatial 1 "$root" > "$root/spatial.log" 2>&1 &
p1=$!
s0=0; s1=0
wait "$p0" || s0=$?
wait "$p1" || s1=$?
if ((s0 || s1)); then
 echo "FAILED global=$s0 spatial=$s1; inspect logs in $root"
 exit 1
fi
python summarize_flip_probe.py runs/erf_training_s1/A6.json "$root/global/probe.json" "$root/spatial/probe.json" | tee "$root/summary.txt"
python - "$root" <<'PY' | tee -a "$root/summary.txt"
import json,sys
from pathlib import Path
root=Path(sys.argv[1])
paths={'A6':Path('runs/erf_training_s1/A6.json'),
       'global':root/'global/probe.json','spatial':root/'spatial/probe.json'}
data={k:json.loads(p.read_text()) for k,p in paths.items()}
for mode in ('global','spatial'):
    d=data[mode]
    assert d['attention_mode']==mode
    rows=d['attention_dependency']
    assert len(rows)==4
    for stage in ('p5_to_p4','p4_to_p3','p3_to_p2'):
        changes=[r[stage] for r in rows]
        print(mode,stage,'responding',sum(v>1e-6 for v in changes),'/',len(changes),
              'max change',max(changes))
s={k:d['summary']['all']['clean'] for k,d in data.items()}
assert all(v['n']==162 for v in s.values())
for k,v in s.items():
    print(k,'upright',100*v['upright'],'worst',100*v['worst_view'],'shared FN',100*v['shared_fn'])
dependency=all(max(r[stage] for r in data['spatial']['attention_dependency'])>1e-6
               for stage in ('p5_to_p4','p4_to_p3','p3_to_p2'))
gate=(dependency and s['spatial']['upright']-max(s['A6']['upright'],s['global']['upright'])>=.005
      and s['spatial']['shared_fn']<=s['A6']['shared_fn'])
print('Spatial attention exploratory gate:',gate)
PY

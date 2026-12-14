#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# Preview only: DRY_RUN=1 bash run_rfb3_intervention_suite.sh
source ./_tools/eloc_preview.sh || exit 2
root="${1:-runs/rfb3_intervention_s1}"
eloc_preview 1 probes post,pre gpus 0,1 output "$root" || exit 2
mkdir -p "$(dirname "$root")"
mkdir "$root" || { echo "Refusing overwrite $root"; exit 1; }
host="${PRANETV2_ROOT:-../PraNet-V2/binary_seg}"
export PYTHONUNBUFFERED=1
CUDA_VISIBLE_DEVICES=0 python -u probe_rfb3_intervention.py --mode post --host-root "$host" --out "$root/post" > "$root/post.log" 2>&1 &
post=$!
CUDA_VISIBLE_DEVICES=1 python -u probe_rfb3_intervention.py --mode pre --host-root "$host" --out "$root/pre" > "$root/pre.log" 2>&1 &
pre=$!
s0=0; s1=0
wait "$post" || s0=$?
wait "$pre" || s1=$?
if (( s0 != 0 || s1 != 0 )); then
    echo "FAILED post=$s0 pre=$s1; inspect $root/{post,pre}.log"
    exit 1
fi
python - "$root" <<'PY' | tee "$root/summary.txt"
import json,sys
from pathlib import Path
from eloc_results import digest
root=Path(sys.argv[1])
runs={}
for mode in ('post','pre'):
    p=root/mode
    if not (p/'COMPLETE').is_file():
        raise ValueError('Incomplete run '+mode)
    r=json.loads((p/'result.json').read_text())
    if r['mode']!=mode or digest(p/'adapter.pth')!=r['adapter_sha256']:
        raise ValueError('Invalid adapter provenance')
    runs[mode]=r
a,b=runs['post'],runs['pre']
for k in ('base_sha256','manifest_sha256','code_commit','parameters','recipe'):
    if a[k]!=b[k]:
        raise ValueError('Unmatched experiment: '+k)
if a['parameters']!=1056:
    raise ValueError('Incorrect trainable parameter budget')
keys=('soft_dice','upright','worst_view','mean_fusion','fn_rate','fp_rate','shared_fn','shared_fp')
base=a['baseline']
other=b['baseline']
for k in keys:
    if abs(base[k]-other[k])>1e-5:
        raise ValueError('Baseline mismatch across GPUs: '+k)
base_rows={r['image']:r for r in base['per_image']}
if len(base_rows)!=162:
    raise ValueError('Wrong baseline coverage')
for r in (a,b):
    if {v['image'] for v in r['selected']['per_image']}!=set(base_rows):
        raise ValueError('Unpaired validation images')
print('Metric (%)                   A6      POST       PRE')
for k in keys:
    print(f"{k:22s} {100*base[k]:9.3f} {100*a['selected'][k]:9.3f} {100*b['selected'][k]:9.3f}")
for mode,r in runs.items():
    s=r['selected']; delta=[v['upright']-base_rows[v['image']]['upright'] for v in s['per_image']]
    print(mode,'epoch',r['selected_epoch'],'wins/losses/ties',sum(x>1e-8 for x in delta),sum(x< -1e-8 for x in delta),sum(abs(x)<=1e-8 for x in delta))
    print({k:s[k] for k in ('recovered','damaged','shared_fn_recovered','shared_fp_recovered','new_fn','new_fp')})
pre=b['selected'];post=a['selected']
gain=pre['upright']-max(base['upright'],post['upright'])
gate=(gain>=.005 and pre['shared_fn']<=base['shared_fn'] and pre['shared_fn']<=post['shared_fn'])
print('PRE hard Dice gain over stronger baseline/control (pp):',100*gain)
print('SCREEN:', 'PASS' if gate else 'FAIL')
print('Exploratory source validation; not proof of external generalization or novelty.')
(root/'screen.json').write_text(json.dumps(dict(pass_gate=gate,gain_pp=100*gain,criterion='>=0.5pp over A6 and POST; shared FN no higher than either'),indent=2)+'\n')
PY

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# Preview only: DRY_RUN=1 bash run_erf_audit.sh
source ./_tools/eloc_preview.sh || exit 2
root="${1:-runs/erf_root_cause_s1}"
eloc_preview 1 probes A6,hard,persistent gpus 0,1 output "$root" || exit 2
mkdir -p "$root"
python probe_erf_root_cause.py --self-test
python probe_erf_gradients.py --self-test
one() {
    local name="$1" gpu="$2" run="$3"
    CUDA_VISIBLE_DEVICES="$gpu" python -u probe_erf_root_cause.py --run "$run" --out "$root/$name.json" > "$root/$name.log" 2>&1 || return $?
    CUDA_VISIBLE_DEVICES="$gpu" python -u probe_erf_gradients.py --run "$run" --out "$root/${name}_grad.json" > "$root/${name}_grad.log" 2>&1 || return $?
}
one A6 0 runs/eloc_validated_s1/A6 &
p0=$!
one hard 1 runs/erf_training_s1/hard &
p1=$!
s0=0; s1=0
wait "$p0" || s0=$?
wait "$p1" || s1=$?
if ((s0 || s1)); then
    echo "FAILED: A6=$s0 hard=$s1; see logs in $root"
    exit 1
fi
one persistent 0 runs/erf_training_s1/persistent
python - "$root" <<'PY' | tee "$root/summary.txt"
import json,sys
from pathlib import Path
root=Path(sys.argv[1])
arms=('A6','hard','persistent')
data={a:json.loads((root/f'{a}.json').read_text()) for a in arms}
grad={a:json.loads((root/f'{a}_grad.json').read_text()) for a in arms}
for a in arms:
    assert data[a]['checkpoint_sha256']==grad[a]['checkpoint_sha256']
    for split in ('train','validation'):
        assert [r['image'] for r in data[a]['results'][split]['per_image']]==[r['image'] for r in data['A6']['results'][split]['per_image']]
    assert [r['images'] for r in grad[a]['per_batch']]==[r['images'] for r in grad['A6']['per_batch']]
def fmt(x,scale=100):
    return 'NA' if x is None else f'{x*scale:.3f}'
for a in arms:
    d=data[a]
    print('\n',a,d['checkpoint_sha256'][:12])
    for key in ('p5_to_p4','p4_to_p3','p3_to_p2'):
        rows=[r[key] for r in d['attention_interventions']]
        print(key,'absent',sum(r['dependency_absent'] for r in rows),'/',len(rows),
              'max source FG change',max(r['source_fg_change'] for r in rows),
              'max downstream change',max(r['downstream_change'] for r in rows))
    for split in ('train','validation'):
        s=d['results'][split]['summary']
        print('\n',split,'n=',d['results'][split]['n'])
        for k in ('raw','normalized'):
            print(k,{q:fmt(v) for q,v in s[k].items()})
        for k in ('raw_soft_dice','norm_soft_dice','raw_shared_fn','norm_shared_fn','raw_shared_fp','norm_shared_fp','shared_jaccard','effective_raw_threshold','saturated_fraction'):
            print(k,fmt(s[k]))
        print('normalization corrected/damaged',s['norm_corrected'],s['norm_damaged'])
        print('head Dice',{k:fmt(v) for k,v in s['head_dice'].items()})
        print('head recoverable FN/FP',s['head_recoverable_fn'],s['head_recoverable_fp'])
        print('grid projection proxy Dice',{k:fmt(v) for k,v in s['grid_proxy'].items()})
        for k in ('fn','fp'):
            print(k,'within boundary pixels',{q:fmt(v) for q,v in s['geometry'][k]['fraction_within'].items()})
        print('missed components',s['geometry']['missed_components'],'/',s['geometry']['gt_components'])
        for k,v in s['selection'].items():
            print(k,'selection fractions (%)',{q:fmt(x) for q,x in v['fraction'].items()},
                  'shared recall raw/norm (%)',fmt(v['shared_raw_recall']),fmt(v['shared_norm_recall']))
    for k,v in grad[a]['summary'].items():
        print('\n',k,'gradient cosine and weighted auxiliary norm ratio')
        for block,q in v.items():
            print(block,fmt(q['mean_cosine'],1),fmt(q['mean_weighted_norm_ratio'],1),
                  'negative batches',q['negative_batches'],'/',q['n_defined'])
PY

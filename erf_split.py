"""Create and verify fixed source-only partitions for the region recovery study.
No benchmark or previously reused ValidationDataset is read. Group metadata
must be supplied, or the investigator must explicitly accept image-level splits.
"""
import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path
from PIL import Image
from eloc_results import pairs, digest

PARTS = ('base_fit','base_val','pixel_fit','region_fit','development')
RATIOS = (.60,.10,.10,.10,.10)
SEED = 20261210

def create(a):
    src=Path(a.source).resolve()
    if src.name!='TrainDataset':
        raise ValueError('Expected original source TrainDataset')
    rows=pairs(src)
    if len(rows)!=1288:
        raise ValueError('Expected original 1288 source pairs')
    if len({r[2] for r in rows})!=len(rows):
        raise ValueError('Exact image duplicates: resolve before splitting')
    if any(Path(r[1]).suffix!='.png' for r in rows):
        raise ValueError('Training loader requires PNG masks')
    names={r[0] for r in rows}
    if a.groups:
        with open(a.groups,newline='') as f:
            records=list(csv.DictReader(f))
        groups={r['image']:r['group'] for r in records}
        if len(groups)!=len(records) or set(groups)!=names or not all(groups.values()):
            raise ValueError('CSV must map every original filename (image,group) exactly once')
    elif a.allow_image_level:
        groups={n:n for n in names}
    else:
        raise ValueError('Supply --groups CSV or explicitly use --allow-image-level')
    by_group={}
    for r in rows:
        by_group.setdefault(groups[r[0]],[]).append(r)
    if len(by_group)<5:
        raise ValueError('Need at least five distinct groups')
    partitions={k:[] for k in PARTS}
    # Largest groups first, reproducible hash ordering for equal sizes.
    ordered=sorted(by_group,key=lambda g:(-len(by_group[g]),hashlib.sha256(f'{SEED}:{g}'.encode()).hexdigest()))
    for g in ordered:
        k=min(range(len(PARTS)),key=lambda i:len(partitions[PARTS[i]])/(len(rows)*RATIOS[i]))
        partitions[PARTS[k]].extend(by_group[g])
    if any(len(v)<20 for v in partitions.values()):
        raise ValueError('Too few images in a partition; inspect group distribution')
    masks=src/'masks' if (src/'masks').is_dir() else src/'gt'
    for im,gt,*_ in rows:
        with Image.open(src/'images'/im) as x, Image.open(masks/gt) as y:
            if x.size!=y.size:
                raise ValueError('Mismatched dimensions: '+im)
    out=Path(a.out).resolve()
    out.mkdir(parents=True,exist_ok=False)
    try:
        for k,rs in partitions.items():
            (out/k/'images').mkdir(parents=True)
            (out/k/'masks').mkdir()
            for im,gt,*_ in rs:
                (out/k/'images'/im).symlink_to(src/'images'/im)
                (out/k/'masks'/gt).symlink_to(masks/gt)
        payload=dict(source=str(src),grouped=bool(a.groups),seed=SEED,
                     groups=groups,parts={k:sorted(v) for k,v in partitions.items()})
        (out/'split.json').write_text(json.dumps(payload,indent=2)+'\n')
        verify(out)
    except BaseException:
        shutil.rmtree(out)
        raise

def verify(root):
    root=Path(root)
    payload=json.loads((root/'split.json').read_text())
    if set(payload['parts'])!=set(PARTS):
        raise ValueError('Wrong partition names')
    seen_hash=set(); seen_groups=set(); seen_names=set()
    for k in PARTS:
        current=pairs(root/k)
        if [list(r) for r in current]!=payload['parts'][k]:
            raise ValueError('Split contents changed: '+k)
        hashes={r[2] for r in current}
        names={r[0] for r in current}
        groups={payload['groups'][n] for n in names}
        if seen_hash&hashes or seen_groups&groups or seen_names&names:
            raise ValueError('Partition overlap: '+k)
        seen_hash.update(hashes); seen_groups.update(groups); seen_names.update(names)
    if len(seen_hash)!=1288 or len(seen_names)!=1288:
        raise ValueError('Wrong total pair count')
    print('Split PASS:',{k:len(payload['parts'][k]) for k in PARTS},
          'grouped:',payload['grouped'],'manifest:',digest(root/'split.json'))
    return payload

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',default='dataset/TrainDataset')
    p.add_argument('--out',required=True)
    p.add_argument('--groups')
    p.add_argument('--allow-image-level',action='store_true')
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    if a.verify:
        verify(a.out)
    else:
        create(a)

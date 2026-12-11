"""Descriptive retrospective audit only. Reads existing probe JSONs and source images.
No model training, no benchmark access, no threshold selection. Similar hashes
flag candidates for review, not confirmed patient/video identity.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
import cv2
from eloc_results import pairs
from erf_split import verify

RUNS={
 'A6':'runs/erf_training_s1/A6.json',
 'hard':'runs/erf_training_s1/hard/probe.json',
 'persistent':'runs/erf_training_s1/persistent/probe.json',
 'global':'runs/binary_attention_s1/global/probe.json',
 'spatial':'runs/binary_attention_s1/spatial/probe.json'}
EXPECTED={'A6':'8ed874497228','hard':'14d93d3b2386','persistent':'79afc26d7f0f',
          'global':'717f0adfdd0a','spatial':'6b96b9773b20'}


def clean_rows(d):
    rows=[r for r in d['per_image'] if r['condition']=='clean']
    result={r['image']:r for r in rows}
    if len(rows)!=162 or len(result)!=162:
        raise ValueError('Wrong source validation coverage')
    return result


def effects(a,b):
    delta=b-a
    return dict(mean_pp=float(delta.mean()*100),
                median_pp=float(np.median(delta)*100),
                wins=int((delta>1e-8).sum()),losses=int((delta<-1e-8).sum()),
                ties=int((abs(delta)<=1e-8).sum()),
                worse_5pp=int((delta<=-.05).sum()),better_5pp=int((delta>=.05).sum()))


def evidence():
    d={k:json.loads(Path(p).read_text()) for k,p in RUNS.items()}
    for k,v in d.items():
        if not v['checkpoint_sha256'].startswith(EXPECTED[k]):
            raise ValueError('Unexpected checkpoint '+k)
    for k in ('global','spatial'):
        if d[k].get('attention_mode')!=k:
            raise ValueError('Attention metadata mismatch '+k)
    rr={k:clean_rows(v) for k,v in d.items()}
    names=sorted(rr['A6'])
    for r in rr.values():
        if set(r)!=set(names):
            raise ValueError('Unpaired image coverage')
        if any(abs(r[n]['area']-rr['A6'][n]['area'])>1e-10 for n in names):
            raise ValueError('Mask area mismatch')
    ar={k:np.array([v[n]['upright'] for n in names]) for k,v in rr.items()}
    base=ar['A6']
    result={'paired':{k:effects(base,v) for k,v in ar.items() if k!='A6'},
            'all_methods_below_0.7':[n for i,n in enumerate(names) if all(v[i]<.7 for v in ar.values())],
            'a6_worst_20':[], 'attention_dependency':{k:d[k].get('attention_dependency',[]) for k in ('global','spatial')}}
    for i in np.argsort(base)[:20]:
        n=names[i]
        r=rr['A6'][n]
        result['a6_worst_20'].append(dict(image=n,area=r['area'],contrast=r['contrast'],
                dice={k:float(v[i]) for k,v in ar.items()},
                shared_fn=r['shared_fn'],shared_fp=r['shared_fp'],oracle=r['pixel_oracle']))
    for threshold in (.5,.7,.85):
        sets={k:set(np.flatnonzero(v<threshold).tolist()) for k,v in ar.items()}
        result['failure_overlap_'+str(threshold)]={k:dict(n=len(s),overlap_a6=len(s&sets['A6']),
            jaccard=len(s&sets['A6'])/len(s|sets['A6']) if s|sets['A6'] else None) for k,s in sets.items()}
    return result


def perceptual(path):
    with Image.open(path) as img:
        rgb=np.array(img.convert('RGB'))
    exact=hashlib.sha256(str(rgb.shape).encode()+rgb.tobytes()).hexdigest()
    small=cv2.resize(rgb,(32,32),interpolation=cv2.INTER_AREA)
    gray=cv2.cvtColor(small,cv2.COLOR_RGB2GRAY).astype(np.float32)
    low=cv2.dct(gray)[:8,:8].flatten()[1:]
    bits=low>np.median(low)
    h=int(''.join('1' if v else '0' for v in bits),2)
    return exact,h


def data_audit(split):
    meta=verify(split)
    roots={'source_train':Path('dataset/TrainDataset'),'source_val':Path('dataset/ValidationDataset')}
    records=[]
    membership={r[0]:k for k,rs in meta['parts'].items() for r in rs}
    original=pairs(roots['source_train'])
    expected=sorted(r for rs in meta['parts'].values() for r in rs)
    if [list(r) for r in original]!=expected:
        raise ValueError('Source train does not match ERF split manifest')
    a6=json.loads(Path('runs/eloc_validated_s1/A6/manifest.json').read_text())
    if [list(r) for r in original]!=a6['train'] or [list(r) for r in pairs(roots['source_val'])]!=a6['validation']:
        raise ValueError('Source manifest differs from A6')
    for key,root in roots.items():
        for im,gt,ih,gh in pairs(root):
            ex,ph=perceptual(root/'images'/im)
            records.append(dict(source=key,partition=membership.get(im,'unknown') if key=='source_train' else 'source_val',
                                image=im,sha=ih,decoded_sha=ex,phash=ph))
    decoded=[];near=[]
    for i,a in enumerate(records):
        for b in records[i+1:]:
            if a['partition']==b['partition']:
                continue
            if a['decoded_sha']==b['decoded_sha']:
                decoded.append([a['partition'],a['image'],b['partition'],b['image']])
            else:
                dist=bin(a['phash']^b['phash']).count('1')
                if dist<=4:
                    near.append([dist,a['partition'],a['image'],b['partition'],b['image']])
    return dict(grouped=meta['grouped'],n=len(records),decoded_exact_cross_partition=decoded,
                perceptual_candidates=sorted(near),warning='pHash distance <=4 flags candidates only; no patient identity inferred; missed near-duplicates possible.')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--split',default='dataset/ERF_s1')
    p.add_argument('--out',required=True)
    a=p.parse_args()
    out=Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    result=dict(evidence=evidence(),source_audit=data_audit(Path(a.split)))
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result['evidence'],indent=2))
    s=result['source_audit']
    print('Source provenance:',s['n'],'images, grouped',s['grouped'])
    print('Decoded-identical cross-partition pairs:',len(s['decoded_exact_cross_partition']))
    print('Perceptual near-duplicate candidates:',len(s['perceptual_candidates']))
    print('Full candidate list:',out)

if __name__=='__main__':
    main()

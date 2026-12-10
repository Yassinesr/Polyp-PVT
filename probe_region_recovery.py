"""Region-level recovery screen using a fresh fixed base and disjoint source splits.
No test benchmarks, no validation reuse, no GT-dependent inference rule.
One candidate edit per image; exact counterfactual hard-Dice utility supervised
on region_fit only. The development split is for screening, not confirmation.
"""
import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from eloc_results import digest
from erf_split import verify
from hosts import get_host, clone_commit
from utils.dataloader import test_dataset
from probe_flip_robustness import norm, dice, VIEWS
from probe_feature_recovery import training_samples, fit, predict, accounting

MIN_AREA_AT_352 = 16
MAX_COMPONENTS = 32
RIDGE = .1


@torch.inference_mode()
def extract(root, model, host, cache):
    cache.mkdir()
    loader=test_dataset(str(root/'images')+'/',str(root/'masks')+'/',352)
    mu=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    rows=[]
    for i in range(loader.size):
        x,gt,name=loader.load_data()
        y=np.asarray(gt)>128
        x=x.cuda()
        pp=[]
        for dims in VIEWS:
            z=host.logit(host.heads(model(x.flip(dims) if dims else x)))
            if dims:
                z=z.flip(dims)
            p=F.interpolate(z,size=y.shape,mode='bilinear',align_corners=False).sigmoid()[0,0].cpu().numpy()
            if not np.isfinite(p).all():
                raise RuntimeError('Nonfinite prediction '+name)
            pp.append(norm(p))
        p=np.stack(pp).astype(np.float32)
        rgb=F.interpolate((x*std+mu).clamp(0,1),size=(88,88),mode='bilinear',align_corners=False)
        grid=rgb[0].cpu().numpy().astype(np.float16)
        path=cache/f'{i:04d}.npz'
        np.savez(path,p=p,y=y,grid=grid)
        rows.append(dict(name=name,path=path,area=float(y.mean())))
        if (i+1)%20==0:
            print(root.name,i+1,'/',loader.size,flush=True)
    return rows


def components(mask):
    minimum=max(1,int(np.ceil(mask.size*MIN_AREA_AT_352/(352*352))))
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),connectivity=8)
    ids=sorted((i for i in range(1,n) if stats[i,cv2.CC_STAT_AREA]>=minimum),
               key=lambda i:(-stats[i,cv2.CC_STAT_AREA],i))[:MAX_COMPONENTS]
    for i in ids:
        x,y,w,h,area=map(int,stats[i])
        yield np.flatnonzero(labels.ravel()==i), (x,y,w,h)


def candidates(p,grid,heads):
    """Inference-only proposal generation; no ground truth or GT size."""
    views=p>=.5
    u=views[0]
    fn,fp=(predict(p,grid,heads[k]) for k in (0,1))
    add=(~u)&(fn>=0)
    rem=u&(fp>=0)
    rgb=F.interpolate(torch.from_numpy(grid.astype(np.float32))[None],size=u.shape,
                      mode='bilinear',align_corners=False)[0].numpy()
    proposals=[('view',True,~u&views.any(0)),('view',False,u&~views.all(0)),
               ('pixel',True,add),('pixel',False,rem)]
    bank=[]
    seen=set()
    h,w=u.shape
    area_u=int(u.sum())
    for source,adding,mask in proposals:
        score=fn if adding else fp
        for ids,box in components(mask):
            sig=(adding,hashlib.sha256(ids.tobytes()).digest())
            if sig in seen:
                continue
            seen.add(sig)
            x,y,bw,bh=box
            vals=p.reshape(3,-1)[:,ids]
            vals_rgb=rgb.reshape(3,-1)[:,ids]
            evidence=score.ravel()[ids]
            # Local context around bbox; no target data. Base mask area is
            # deliberately used instead of oracle lesion area.
            pad=max(1,round(min(h,w)*.02))
            roi=(slice(max(0,y-pad),min(h,y+bh+pad)),
                 slice(max(0,x-pad),min(w,x+bw+pad)))
            f=np.array([float(adding),float(source=='pixel'),
                np.log1p(len(ids))/np.log1p(u.size),
                len(ids)/max(1,area_u+len(ids)), area_u/u.size,
                bw/w,bh/h,(x+bw/2)/w,(y+bh/2)/h,len(ids)/(bw*bh),
                *vals.mean(1),*vals.std(1),*vals_rgb.mean(1),*vals_rgb.std(1),
                np.mean(vals.max(0)-vals.min(0)),np.mean(evidence),np.std(evidence),
                u[roi].mean(),p[0][roi].mean()],dtype=np.float64)
            bank.append(dict(ids=ids,adding=adding,source=source,features=f,
                             confidence=float(evidence.mean())))
    return u,views,add,rem,bank


def edit(u,c):
    if c is None:
        return u.copy()
    z=u.copy()
    z.ravel()[c['ids']]=c['adding']
    return z


def utility(u,y,c):
    t=int((u&y).sum())
    d=int(u.sum()+y.sum())
    n=len(c['ids'])
    hits=int(y.ravel()[c['ids']].sum())
    sign=1 if c['adding'] else -1
    return (2*(t+sign*hits)+1e-8)/(d+sign*n+1e-8)-(2*t+1e-8)/(d+1e-8)


def read(row):
    with np.load(row['path']) as f:
        return f['p'],f['y'],f['grid']


def fit_utility(rows,heads):
    X=[]; Y=[]; W=[]
    for r in rows:
        p,y,g=read(r)
        u,_,_,_,bank=candidates(p,g,heads)
        for c in bank:
            X.append(c['features'])
            Y.append(utility(u,y,c))
            W.append(1/len(bank))
    if len(X)<20:
        raise RuntimeError('Too few region proposals')
    X,Y,W=np.asarray(X),np.asarray(Y),np.asarray(W)
    W/=W.sum()
    mu=(W[:,None]*X).sum(0)
    std=np.sqrt((W[:,None]*(X-mu)**2).sum(0)).clip(1e-6)
    Z=np.column_stack([np.ones(len(X)),(X-mu)/std])
    regularizer=np.eye(Z.shape[1])*RIDGE
    regularizer[0,0]=0
    beta=np.linalg.solve(Z.T@(W[:,None]*Z)+regularizer,Z.T@(W*Y))
    print('Utility fit:',len(X),'proposals on',len(rows),'images')
    return mu,std,beta


def estimate(c,model):
    mu,std,beta=model
    return float(beta[0]+((c['features']-mu)/std)@beta[1:])


def choose(bank, key):
    # no-op if all candidates have non-positive estimated benefit
    if not bank:
        return None
    best=max(bank,key=key)
    return best if key(best)>0 else None


def evaluate(row,heads,model):
    p,y,g=read(row)
    u,views,add,rem,bank=candidates(p,g,heads)
    selection=choose(bank,lambda c:estimate(c,model))
    confidence=choose(bank,lambda c:c['confidence'])
    largest=choose(bank,lambda c:len(c['ids']))
    oracle=choose(bank,lambda c:utility(u,y,c))
    masks={'upright':u,'union':views.any(0),'intersection':views.all(0),
           'mean':p.mean(0)>=.5,'pixel_add':u|add,'pixel_remove':u&~rem,
           'pixel_both':(u|add)&~rem,'largest_region':edit(u,largest),
           'confidence_region':edit(u,confidence),'utility_region':edit(u,selection),
           'single_region_oracle':edit(u,oracle)}
    # Same bank, one edit max. Oracle not a deployable inference rule.
    base=dice(u,y)
    results={}
    for k,m in masks.items():
        ds=dice(m,y)
        results[k]=dict(dice=ds,delta=ds-base,edited=int((m!=u).sum()),
                        fn=int((~m&y).sum()),gt=int(y.sum()),
                        **accounting(u,y,m,views))
    assert results['single_region_oracle']['dice']+1e-10>=max(
        results[k]['dice'] for k in ('upright','largest_region','confidence_region','utility_region'))
    return dict(image=row['name'],area=row['area'],candidates=len(bank),results=results)


def aggregate(rows):
    if not rows:
        return {}
    out={}
    for k in rows[0]['results']:
        rr=[r['results'][k] for r in rows]
        count_fields=[f for f in rr[0] if f not in ('dice','delta')]
        d={f:sum(r[f] for r in rr) for f in count_fields}
        d.update(dice=float(np.mean([r['dice'] for r in rr])),
                 delta=float(np.mean([r['delta'] for r in rr])),
                 harmed_images=sum(r['delta'] < -1e-10 for r in rr),
                 improved_images=sum(r['delta'] > 1e-10 for r in rr),
                 edited_images=sum(r['edited']>0 for r in rr),
                 net=d['corrected']-d['damaged'],
                 fn_rate=d['fn']/max(1,d['gt']))
        d['precision']=d['corrected']/d['edited'] if d['edited'] else None
        out[k]=d
    return out


def self_test():
    y=np.array([[1,1,0],[0,1,0]],dtype=bool)
    u=np.array([[1,0,0],[0,1,1]],dtype=bool)
    for c in [dict(ids=np.array([1]),adding=True),dict(ids=np.array([5]),adding=False),
              dict(ids=np.array([2]),adding=True),dict(ids=np.array([0]),adding=False)]:
        np.testing.assert_allclose(utility(u,y,c),dice(edit(u,c),y)-dice(u,y),atol=1e-12)
    assert choose([1,2],lambda x:-x) is None
    assert choose([1,2],lambda x:x)==2
    mask=np.zeros((20,20),dtype=bool)
    mask[1:4,1:4]=True; mask[10:13,10:13]=True
    cc=list(components(mask))
    assert len(cc)==2 and all(len(ids)==9 for ids,_ in cc)
    assert not edit(u,None) is u and np.array_equal(edit(u,None),u)
    print('Region utility, proposal, no-op tests PASS')


def run(a):
    self_test()
    torch.set_num_threads(2)
    split=Path(a.split)
    meta=verify(split)
    run_dir=Path(a.run)
    if not (run_dir/'COMPLETE').is_file():
        raise ValueError('Incomplete base')
    if digest(split/'split.json')!=(run_dir/'split.sha256').read_text().strip():
        raise ValueError('Split manifest mismatch')
    ck=run_dir/'checkpoints/PolypPVT.pth'
    sha=digest(ck)
    if sha!=(run_dir/'checkpoint.sha256').read_text().split()[0]:
        raise ValueError('Checkpoint mismatch')
    prov=(run_dir/'provenance.txt').read_text().splitlines()
    if clone_commit(a.host_root)!=prov[1]:
        raise ValueError('Host code commit mismatch')
    weight=Path(a.host_root)/'models/res2net50_v1b_26w_4s-3cf99910.pth'
    if digest(weight)!=prov[2].split()[0]:
        raise ValueError('Host pretrained weight mismatch')
    out=Path(a.out)
    if out.exists():
        raise SystemExit('Refusing overwrite '+str(out))
    out.parent.mkdir(parents=True,exist_ok=True)
    host=get_host('pranetv2',a.host_root)
    host.preflight()
    model=host.build()
    model.load_state_dict(torch.load(ck,map_location='cpu'))
    model.cuda().eval()
    with tempfile.TemporaryDirectory(prefix='erf_regions_',dir=out.parent) as t:
        cache=Path(t)
        pixels=extract(split/'pixel_fit',model,host,cache/'pixels')
        regions=extract(split/'region_fit',model,host,cache/'regions')
        development=extract(split/'development',model,host,cache/'development')
        for key,rr in [('pixel_fit',pixels),('region_fit',regions),('development',development)]:
            if len(rr)!=len(meta['parts'][key]):
                raise ValueError('Unexpected split coverage '+key)
        del model
        torch.cuda.empty_cache()
        samples=training_samples(pixels)
        heads={k:fit(samples[k],6) for k in (0,1)}
        del samples
        reg=fit_utility(regions,heads)
        rows=[evaluate(r,heads,reg) for r in development]
    summary=aggregate(rows)
    t=summary['utility_region']
    strongest=max(summary[k]['dice'] for k in ('upright','union','intersection','mean',
        'pixel_add','pixel_remove','pixel_both','largest_region','confidence_region'))
    gate=bool(t['delta']>=.005 and t['dice']-strongest>=.005 and t['net']>0
              and t['fn']<=summary['upright']['fn'])
    payload=dict(checkpoint_sha256=sha,split_sha256=digest(split/'split.json'),
                 base_commit=prov[0],code_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                 grouped=meta['grouped'],metric='normalized hard Dice at .5',
                 n=len(rows),summary=summary,small=aggregate([r for r in rows if r['area']<=.02]),
                 gate=gate,gate_margin=.005,per_image=rows,
                 limitations='One-edit screen; no capacity- or exact edit-budget-matched neural refiner. Source development is not independent external confirmation.')
    out.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    print('method                     Dice    delta     recovered      damaged       shared     edits   harmed images')
    for k,d in summary.items():
        print(f"{k:24s} {100*d['dice']:7.3f} {100*d['delta']:+8.3f} {d['corrected']:12d} {d['damaged']:12d} {d['shared_corrected']:12d} {d['edited']:9d} {d['harmed_images']:8d}")
    print('Region recovery feasibility gate:',gate)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--split')
    p.add_argument('--run')
    p.add_argument('--out')
    p.add_argument('--host-root',default='../PraNet-V2/binary_seg')
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if a.self_test:
        self_test()
    elif a.split and a.run and a.out:
        run(a)
    else:
        p.error('--split, --run, --out required')

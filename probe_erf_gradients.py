"""Snapshot gradient audit on deterministic source-training batches.

Train-mode forward, full batches of eight at 352, FP32, no optimizer step.
Restore buffers and RNG before replay and after each measurement. This tests
local gradient interaction at a trained checkpoint, not the historical
optimization trajectory or causal impact on eventual validation performance.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torchvision import transforms

from eloc_results import pairs,digest
from hosts import get_host,clone_commit
from utils.dataloader import test_dataset
from Train_noaug import _rng_snapshot,_rng_restore
from lib.erf_training import choose_masks,recovery_loss,WEIGHT
from lib.per_image_loss import structure_loss_fgbg_per_image
from probe_erf_root_cause import PIN, SEED

BATCH=8
N_BATCH=4
DIMS=((),(-1,),(-2,))


def flip(t,dims):
    return t.flip(dims) if dims else t


def block(name):
    if name.startswith('backbone.layer'):
        return name.split('.')[1]
    if name.startswith('backbone.'):
        return 'stem'
    if name.startswith(('rfb','agg1')):
        return 'aggregation'
    if name.startswith(('ra2','ra3','ra4')):
        return name[:3]
    return 'other'


def restore(buffers):
    with torch.no_grad():
        for b,v in buffers:
            b.copy_(v)


def add_grad(acc, grads):
    for i,g in enumerate(grads):
        if g is not None:
            q=g.detach().float().cpu()
            if acc[i] is None:
                acc[i]=q.clone()
            else:
                acc[i].add_(q)


def alignment(names,supervised,aux):
    stats={}
    for key in ['all']+sorted(set(map(block,names))):
        ss=aa=dot=0.
        for name,s,a in zip(names,supervised,aux):
            if key!='all' and block(name)!=key:
                continue
            if s is not None:
                ss+=float(s.square().sum())
            if a is not None:
                aa+=float(a.square().sum())
            if s is not None and a is not None:
                dot+=float((s*a).sum())
        stats[key]=dict(cosine=dot/(ss*aa)**.5 if ss and aa else None,
                        weighted_norm_ratio=WEIGHT*(aa/ss)**.5 if ss else None,
                        supervised_norm=ss**.5/3, auxiliary_norm=aa**.5/3)
    return stats


def audit_batch(model,host,x,y):
    names,params=zip(*[(n,p) for n,p in model.named_parameters() if p.requires_grad])
    buffers=[(b,b.detach().clone()) for b in model.buffers()]
    rng=_rng_snapshot()
    totals={k:[None]*len(params) for k in ('sup','hard','persistent')}
    try:
        with torch.no_grad():
            z=[flip(host.logit(host.heads(model(flip(x,d)))),d).float() for d in DIMS]
            masks={k:choose_masks(z,y,k) for k in ('hard','persistent')}
        restore(buffers)
        _rng_restore(rng)
        values={k:0. for k in totals}
        for i,d in enumerate(DIMS):
            h=host.heads(model(flip(x,d)))
            yy=flip(y,d)
            sup=sum(structure_loss_fgbg_per_image(h[k],h[k+4],yy,1-yy)
                    for k in (3,2,1,0)).mean()
            logit=flip(host.logit(h),d).float()
            torch.testing.assert_close(logit.detach(),z[i],rtol=1e-4,atol=1e-4)
            losses=dict(sup=sup,**{k:recovery_loss(logit,y,masks[k][i]) for k in masks})
            for j,(key,loss) in enumerate(losses.items()):
                values[key]+=float(loss.detach())/3
                grads=torch.autograd.grad(loss,params,retain_graph=j<2,allow_unused=True)
                if any(g is not None and not torch.isfinite(g).all() for g in grads):
                    raise ValueError('Nonfinite gradient')
                add_grad(totals[key],grads)
                del grads
            del losses,h,sup,logit
        return dict(loss=values,**{k:alignment(names,totals['sup'],totals[k])
                                   for k in ('hard','persistent')})
    finally:
        restore(buffers)
        _rng_restore(rng)


def self_test():
    a=alignment(['backbone.layer1.a'],[torch.tensor([1.,0.])],[torch.tensor([-2.,0.])])
    assert a['all']['cosine']==-1 and a['all']['weighted_norm_ratio']==2*WEIGHT
    print('Gradient accounting self-test PASS')


def run(a):
    self_test()
    torch.set_num_threads(2)
    torch.manual_seed(41)
    torch.cuda.manual_seed_all(41)
    r=Path(a.run);out=Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    if not (r/'COMPLETE').is_file():
        raise ValueError('Incomplete run')
    ck=r/'checkpoints/PolypPVT.pth'
    sha=digest(ck)
    if sha!=(r/'checkpoint.sha256').read_text().split()[0]:
        raise ValueError('Checkpoint digest mismatch')
    recipe=(r/'recipe.txt').read_text().splitlines()
    if clone_commit(a.host_root)!=PIN or recipe[1]!=PIN:
        raise ValueError('Host commit mismatch')
    if digest(Path(a.host_root)/'models/res2net50_v1b_26w_4s-3cf99910.pth')!=recipe[2].split()[0]:
        raise ValueError('Pretrained weight mismatch')
    root=Path('dataset/TrainDataset')
    actual=pairs(root)
    if [list(v) for v in actual]!=json.loads((r/'manifest.json').read_text())['train']:
        raise ValueError('Training manifest mismatch')
    masks=root/'masks' if (root/'masks').is_dir() else root/'gt'
    loader=test_dataset(str(root/'images')+'/',str(masks)+'/',352)
    if loader.size!=len(actual):
        raise ValueError('Loader count mismatch')
    ids=sorted(range(loader.size),key=lambda i:hashlib.sha256((SEED+actual[i][0]).encode()).hexdigest())[:BATCH*N_BATCH]
    transform=transforms.Compose([transforms.Resize((352,352)),transforms.ToTensor()])
    host=get_host('pranetv2',a.host_root);host.preflight()
    model=host.build()
    model.load_state_dict(torch.load(ck,map_location='cpu'))
    model.cuda().train()
    rows=[]
    for j in range(N_BATCH):
        xx=[];yy=[];names=[]
        for i in ids[j*BATCH:(j+1)*BATCH]:
            loader.index=i
            x,g,n=loader.load_data()
            xx.append(x); yy.append(transform(g)); names.append(n)
        row=audit_batch(model,host,torch.cat(xx).cuda(),torch.stack(yy).cuda())
        rows.append(dict(images=names,**row))
        print('batch',j+1,'/',N_BATCH,
              {k:row[k]['all'] for k in ('hard','persistent')},flush=True)
    summary={}
    for k in ('hard','persistent'):
        summary[k]={}
        for group in rows[0][k]:
            stats=[r[k][group] for r in rows]
            cs=[s['cosine'] for s in stats if s['cosine'] is not None]
            rs=[s['weighted_norm_ratio'] for s in stats if s['weighted_norm_ratio'] is not None]
            summary[k][group]=dict(mean_cosine=float(np.mean(cs)) if cs else None,
                negative_batches=sum(v<0 for v in cs),n_defined=len(cs),
                mean_weighted_norm_ratio=float(np.mean(rs)) if rs else None)
    payload=dict(checkpoint_sha256=sha,host_commit=PIN,batch_size=BATCH,batches=N_BATCH,
        scope='FP32 train mode, fixed 352 scale, trained snapshot, no updates; not historical gradients',
        summary=summary,per_batch=rows)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary,indent=2,allow_nan=False))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run');p.add_argument('--out')
    p.add_argument('--host-root',default='../PraNet-V2/binary_seg')
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if a.self_test:
        self_test()
    elif a.run and a.out:
        run(a)
    else:
        p.error('--run and --out required')

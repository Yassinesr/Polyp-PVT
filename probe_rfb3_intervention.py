"""Controlled RFB3 information-utilization screen; no new dataset partitions.

Frozen legacy A6 checkpoint, original 1288 train / 162 val. Both arms inject
an identical zero-initialized 32x32 pointwise residual into RFB3's output.
Only the residual input differs: 32-dimensional standardized PCA of layer3
(pre) vs RFB3 output (post). PCA fit on identical source-train samples only.
Backbone, RFB, aggregation, refinement and BN statistics stay frozen.
This is a diagnostic intervention, not a reproduction of full A6 training.
"""
import argparse
import json
import random
import subprocess
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from eloc_results import pairs, digest
from hosts import get_host, clone_commit, _boundary_weight
from lib.binary_attention import PIN, recorded_mode
from probe_flip_robustness import VIEWS, measure, norm
from utils.dataloader import PolypDataset, test_dataset

SEED=173
SIZE=352
BATCH=8
EPOCHS=6
LR=1e-3
DIM=32
BASE_SHA='8ed8744972287cf7ad14fb89b7976380f8a7de215d774a7aea6684c6f7e70266'


def mask_dir(root):
    return root/('masks' if (root/'masks').is_dir() else 'gt')


def seed():
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True


def fit_projection(x):
    """Standardize channels, retain 32 PCA components, standardize scores.
    Fold the affine projection into a fixed 1x1 convolution."""
    x=x.float()
    mu=x.mean(0);sd=x.std(0,unbiased=False).clamp_min(1e-4)
    z=(x-mu)/sd
    torch.manual_seed(SEED)
    _,_,v=torch.pca_lowrank(z,q=DIM,center=False,niter=2)
    p=z@v
    pm=p.mean(0);ps=p.std(0,unbiased=False).clamp_min(1e-4)
    w=(v/ps[None,:])/sd[:,None]
    b=-(mu@w)-pm/ps
    return w.T.contiguous()[:,:,None,None],b.contiguous()


class Intervention:
    def __init__(self,model,mode,w,b):
        self.mode=mode
        self.w=w.cuda();self.b=b.cuda()
        self.adapter=nn.Conv2d(DIM,DIM,1,bias=True).cuda()
        nn.init.zeros_(self.adapter.weight);nn.init.zeros_(self.adapter.bias)
        self.enabled=True
        self.before=None
        self.handles=[
            model.backbone.layer3.register_forward_hook(self.capture),
            model.rfb3_1.register_forward_hook(self.inject)]
    def capture(self,_,__,out):
        self.before=out.detach()
    def inject(self,_,__,out):
        if not self.enabled:
            return out
        x=self.before if self.mode=='pre' else out.detach()
        if x is None or x.shape[-2:]!=out.shape[-2:] or out.shape[1]!=DIM:
            raise RuntimeError('Unexpected stage shape')
        z=F.conv2d(x,self.w,self.b)
        return out+self.adapter(z)
    def close(self):
        for h in self.handles:
            h.remove()


@torch.no_grad()
def projection_samples(model,ds,mode):
    captured={}
    module=model.backbone.layer3 if mode=='pre' else model.rfb3_1
    h=module.register_forward_hook(lambda _,__,out:captured.update(x=out.detach()))
    rng=np.random.default_rng(SEED)
    result=[]
    try:
        for i in rng.choice(len(ds),64,replace=False):
            x=ds[int(i)][0][None].cuda()
            for dims in VIEWS:
                model(x.flip(dims) if dims else x)
                f=captured['x'][0].flatten(1).T
                ids=rng.choice(f.shape[0],32,replace=False)
                result.append(f[torch.as_tensor(ids,device=f.device)].cpu())
    finally:
        h.remove()
    data=torch.cat(result)
    if not torch.isfinite(data).all():
        raise ValueError('Nonfinite projection samples')
    return fit_projection(data)


def loss(z,y):
    # Final-output foreground structure loss, fixed for both arms.
    # Explicit weighted BCE, unlike deprecated stock reduce='none'.
    w=_boundary_weight(y)
    bce=(F.binary_cross_entropy_with_logits(z,y,reduction='none')*w).sum((2,3))/w.sum((2,3))
    p=z.sigmoid()
    inter=(p*y*w).sum((2,3))
    union=((p+y)*w).sum((2,3))
    return (bce+1-(inter+1)/(union-inter+1)).mean()


@torch.no_grad()
def validate(model,host,root,full=False,reference=None):
    loader=test_dataset(str(root/'images')+'/',str(mask_dir(root))+'/',SIZE)
    if loader.size!=162:
        raise ValueError('Validation coverage mismatch')
    soft=[];rows=[];masks={}
    for _ in range(loader.size):
        x,g,name=loader.load_data()
        x=x.cuda()
        target=np.asarray(g,dtype=np.float32)
        target=target/(target.max()+1e-8)
        y=np.asarray(g)>128
        if not y.any():
            raise ValueError('Empty validation mask '+name)
        probs=[]
        for dims in VIEWS if full else ((),):
            z=host.logit(host.heads(model(x.flip(dims) if dims else x)))
            if dims:
                z=z.flip(dims)
            p=F.interpolate(z,size=y.shape,mode='bilinear',align_corners=False).sigmoid()[0,0].cpu().numpy()
            if not np.isfinite(p).all():
                raise RuntimeError('Nonfinite prediction')
            probs.append(p)
        p=probs[0]
        p=(p-p.min())/(p.max()-p.min()+1e-8)
        soft.append(float(format((2*(p*target).sum()+1)/(p.sum()+target.sum()+1),'.4f')))
        if full:
            pp=np.stack(probs)
            hard=np.stack([norm(t)>=.5 for t in pp])
            r=dict(image=name,**measure(pp,y))
            if reference is None:
                masks[name]=hard
            else:
                orig=reference[name]
                if orig.shape!=hard.shape:
                    raise ValueError('Mask shape mismatch')
                old=orig[0];new=hard[0]
                shared_fn=y&~orig.any(0)
                shared_fp=~y&orig.all(0)
                r.update(recovered=int(((old!=y)&(new==y)).sum()),
                         damaged=int(((old==y)&(new!=y)).sum()),
                         shared_fn_recovered=int((shared_fn&new).sum()),
                         shared_fp_recovered=int((shared_fp&~new).sum()),
                         new_fn=int((old&y&~new).sum()),
                         new_fp=int((~old&~y&new).sum()))
            rows.append(r)
    result=dict(soft_dice=float(np.mean(soft)))
    if full:
        for k in ('upright','worst_view','mean_fusion','fn_rate','fp_rate','shared_fn','shared_fp'):
            result[k]=float(np.mean([r[k] for r in rows]))
        if reference is not None:
            for k in ('recovered','damaged','shared_fn_recovered','shared_fp_recovered','new_fn','new_fp'):
                result[k]=sum(r[k] for r in rows)
        result['per_image']=rows
    return result,masks


def smoke(model,host,iv,x,y):
    iv.enabled=False
    with torch.no_grad():
        base=[t.clone() for t in host.heads(model(x))]
    iv.enabled=True
    with torch.no_grad():
        identity=host.heads(model(x))
        for a,b in zip(base,identity):
            torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6)
        iv.adapter.bias.fill_(.1)
        changed=host.heads(model(x))
        for k in (0,1,2,4,5,6):
            torch.testing.assert_close(base[k],changed[k],rtol=1e-5,atol=1e-6)
        if (base[3]-changed[3]).abs().max().item()<=1e-6:
            raise RuntimeError('RFB3 perturbation did not reach foreground aggregate head')
        iv.adapter.bias.zero_()
    z=host.logit(host.heads(model(x)))
    l=loss(z,y);l.backward()
    grads=[p.grad for p in iv.adapter.parameters()]
    if any(g is None or not torch.isfinite(g).all() for g in grads) or sum(float(g.abs().sum()) for g in grads)==0:
        raise RuntimeError('Missing adapter gradient')
    if any(p.grad is not None for p in model.parameters()):
        raise RuntimeError('Frozen base received gradients')
    iv.adapter.zero_grad(set_to_none=True)
    print('PASS: zero identity, isolated aggregate path, finite adapter gradients, frozen base',flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--mode',required=True,choices=('pre','post'))
    p.add_argument('--out',required=True)
    p.add_argument('--base',default='runs/eloc_validated_s1/A6')
    p.add_argument('--host-root',default='../PraNet-V2/binary_seg')
    a=p.parse_args()
    seed()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    run=Path(a.base)
    if not (run/'COMPLETE').is_file() or recorded_mode(run)!='legacy':
        raise ValueError('Expected completed original legacy A6')
    ck=run/'checkpoints/PolypPVT.pth'
    sha=digest(ck)
    if sha!=BASE_SHA or sha!=(run/'checkpoint.sha256').read_text().split()[0]:
        raise ValueError('A6 checkpoint mismatch')
    train=Path('dataset/TrainDataset');val=Path('dataset/ValidationDataset')
    manifest=json.loads((run/'manifest.json').read_text())
    for key,root,n in (('train',train,1288),('validation',val,162)):
        actual=pairs(root)
        if len(actual)!=n or [list(r) for r in actual]!=manifest[key]:
            raise ValueError('Locked standard split mismatch '+key)
    old=(run/'recipe.txt').read_text().splitlines()
    host=get_host('pranetv2',a.host_root);host.preflight()
    if clone_commit(a.host_root)!=PIN or old[1]!=PIN or digest(Path(host.weights))!=old[2].split()[0]:
        raise ValueError('Pinned host or pretrained weight mismatch')
    base_state=torch.load(ck,map_location='cpu')
    model=host.build()
    model.load_state_dict(base_state)
    model.cuda().eval().requires_grad_(False)
    ds=PolypDataset(str(train/'images')+'/',str(mask_dir(train))+'/',SIZE,False)
    if len(ds)!=1288:
        raise ValueError('Training loader dropped images')
    w,b=projection_samples(model,ds,a.mode)
    seed()
    iv=Intervention(model,a.mode,w,b)
    try:
        x,y=ds[0]
        smoke(model,host,iv,x[None].cuda(),y[None].cuda())
        iv.enabled=False
        base,refs=validate(model,host,val,full=True)
        if abs(base['upright']-.9174081131)>.0002:
            raise ValueError('Baseline hard Dice does not reproduce prior A6')
        print('Frozen baseline', {k:v for k,v in base.items() if k!='per_image'},flush=True)
        iv.enabled=True
        opt=torch.optim.Adam(iv.adapter.parameters(),lr=LR)
        generator=torch.Generator().manual_seed(SEED)
        loader=torch.utils.data.DataLoader(ds,batch_size=BATCH,shuffle=True,num_workers=4,
                                           generator=generator,pin_memory=True)
        best=base['soft_dice'];selected=0
        def save(epoch):
            torch.save(dict(mode=a.mode,base_sha256=sha,projection_w=w,projection_b=b,
                            adapter=iv.adapter.state_dict(),epoch=epoch,
                            manifest_sha256=digest(run/'manifest.json')),out/'adapter.pth')
        save(0)
        history=[]
        for epoch in range(1,EPOCHS+1):
            total=0.
            for step,(x,y) in enumerate(loader,1):
                x=x.cuda(non_blocking=True);y=y.cuda(non_blocking=True)
                opt.zero_grad(set_to_none=True)
                for dims in VIEWS:
                    z=host.logit(host.heads(model(x.flip(dims) if dims else x)))
                    l=loss(z,y.flip(dims) if dims else y)/3
                    if not torch.isfinite(l):
                        raise RuntimeError('Nonfinite training loss')
                    l.backward();total+=float(l.detach())
                nn.utils.clip_grad_norm_(iv.adapter.parameters(),.5,error_if_nonfinite=True)
                opt.step()
                if step%40==0:
                    print('Epoch',epoch,'/',EPOCHS,'step',step,'/',len(loader),'loss',total/step,flush=True)
            scores,_=validate(model,host,val)
            history.append(dict(epoch=epoch,train_loss=total/len(loader),**scores))
            print('Epoch',epoch,'validation soft Dice',scores['soft_dice'],flush=True)
            if scores['soft_dice']>best:
                best=scores['soft_dice'];selected=epoch;save(epoch)
        saved=torch.load(out/'adapter.pth',map_location='cpu')
        iv.adapter.load_state_dict(saved['adapter'])
        final,_=validate(model,host,val,full=True,reference=refs)
        for k,v in model.state_dict().items():
            if not torch.equal(v.cpu(),base_state[k]):
                raise RuntimeError('Frozen base changed: '+k)
        result=dict(mode=a.mode,base_sha256=sha,manifest_sha256=digest(run/'manifest.json'),
                    adapter_sha256=digest(out/'adapter.pth'),code_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                    selected_epoch=selected,parameters=sum(p.numel() for p in iv.adapter.parameters()),
                    history=history,baseline=base,selected=final,
                    recipe=dict(seed=SEED,epochs=EPOCHS,lr=LR,batch=BATCH,size=SIZE,views=['I','H','V'],
                                selection='best source validation soft Dice including epoch 0',frozen=True))
        (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        (out/'COMPLETE').write_text('complete\n')
        print('Selected epoch',selected,'metrics',{k:v for k,v in final.items() if k!='per_image'},flush=True)
    finally:
        iv.close()


if __name__=='__main__':
    main()

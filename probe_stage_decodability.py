"""Diagnostic readouts, not a new segmentation architecture.

Use the existing ERF base-fit checkpoint. Fit readouts on pixel_fit+region_fit;
score only on the pre-existing development partition, never on benchmarks or
the 162-image checkpoint-selection set. Development has been inspected before
and is exploratory; group independence is limited by split metadata.
"""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import cv2

from eloc_results import digest
from erf_split import verify
from hosts import get_host, clone_commit
from probe_erf_root_cause import PIN
from probe_flip_robustness import norm, VIEWS
from utils.dataloader import test_dataset

SIZE=352
SAMPLE=32
PCA_DIM=32
REG=.01
SEED=173
LAYERS=('backbone.layer1','backbone.layer2','backbone.layer3','backbone.layer4',
        'rfb2_1','rfb3_1','rfb4_1','ra2_conv3','ra3_conv3','ra4_conv4')


def sample_features(t,ids):
    yy,xx=np.divmod(ids,SIZE)
    coords=np.stack([2*(xx+.5)/SIZE-1,2*(yy+.5)/SIZE-1],1)
    g=torch.as_tensor(coords,device=t.device,dtype=torch.float32)[None,None]
    return F.grid_sample(t.float(),g,padding_mode='border',align_corners=False)[0,:,0].T


def resize(t):
    return F.interpolate(t.float(),size=(SIZE,SIZE),mode='bilinear',align_corners=False)


class Extractor:
    def __init__(self,model,host):
        self.model=model;self.host=host;self.features={};self.handles=[]
        for name in LAYERS:
            def save(_,__,out,k=name):
                self.features[k]=out.detach()
            self.handles.append(model.get_submodule(name).register_forward_hook(save))

    @torch.inference_mode()
    def extract(self,x):
        pp=[];logits=[];upright=None
        for i,dims in enumerate(VIEWS):
            self.features.clear()
            h=self.host.heads(self.model(x.flip(dims) if dims else x))
            z=self.host.logit(h)
            if dims:
                z=z.flip(dims)
            z=resize(z)[0,0]
            logits.append(z.cpu().numpy())
            pp.append(norm(z.sigmoid().cpu().numpy()))
            if i==0:
                if set(self.features)!=set(LAYERS):
                    raise ValueError('Missing expected layers')
                upright={k:(F.relu(v) if k.startswith('ra') else v) for k,v in self.features.items()}
                upright['layer1_down8']=F.avg_pool2d(upright['backbone.layer1'],2)
                upright['rgb']=x
                upright['head_logits']=torch.cat(h[:4]+h[4:],dim=1)
        return upright,np.stack(pp)>=.5,np.stack(logits)

    def close(self):
        for h in self.handles:
            h.remove()


def rows(root,extractor):
    loader=test_dataset(str(root/'images')+'/',str(root/'masks')+'/',SIZE)
    for i in range(loader.size):
        x,g,name=loader.load_data()
        y=cv2.resize((np.asarray(g)>128).astype(np.uint8),(SIZE,SIZE),
                     interpolation=cv2.INTER_NEAREST).astype(bool)
        if not y.any() or y.all():
            raise ValueError('Degenerate diagnostic mask '+name)
        features,views,logits=extractor.extract(x.cuda())
        yield name,y,features,views,logits


def fit_samples(root,extractor):
    rng=np.random.default_rng(SEED)
    data={};labels=[];weights=[]
    for part in ('pixel_fit','region_fit'):
        for i,(name,y,feat,views,_) in enumerate(rows(root/part,extractor)):
            ids=[];w=[]
            # Equal weight per class per image, restoring within-class prevalence
            # after oversampling errors relative to the frozen upright prediction.
            for cls in (False,True):
                n=int((y==cls).sum())
                for pred in (False,True):
                    pool=np.flatnonzero((y==cls)&(views[0]==pred))
                    if len(pool)==0:
                        continue
                    take=rng.choice(pool,min(SAMPLE,len(pool)),replace=False)
                    ids.extend(take.tolist());w.extend([len(pool)/(n*len(take))]*len(take))
            ids=np.asarray(ids)
            labels.append(y.ravel()[ids].astype(np.float32))
            weights.append(np.asarray(w,np.float32))
            for k,t in feat.items():
                data.setdefault(k,[]).append(sample_features(t,ids).cpu().numpy())
            if (i+1)%30==0:
                print('fit sample',part,i+1,flush=True)
    return data,np.concatenate(labels),np.concatenate(weights)


def linear_fit(x,y,w):
    # x already standardized, fixed regularizer for every layer.
    theta=torch.zeros(x.shape[1],device=x.device,requires_grad=True)
    b=torch.zeros((),device=x.device,requires_grad=True)
    opt=torch.optim.LBFGS([theta,b],max_iter=60,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad()
        loss=(F.binary_cross_entropy_with_logits(x@theta+b,y,reduction='none')*w).sum()+REG*theta.square().sum()
        loss.backward()
        return loss
    opt.step(closure)
    return theta.detach(),b.detach()


def fit(data,labels,weights):
    y=torch.tensor(labels,device='cuda')
    w=torch.tensor(weights,device='cuda');w/=w.sum()
    models={}
    for k,parts in data.items():
        x=torch.from_numpy(np.concatenate(parts)).cuda().float()
        mu=(x*w[:,None]).sum(0)
        sd=((x-mu).square()*w[:,None]).sum(0).sqrt().clamp_min(1e-4)
        z=(x-mu)/sd
        theta,b=linear_fit(z,y,w)
        q=theta/sd
        models[k+'/full_linear']=(q,b-mu@q,None)
        if z.shape[1]>=PCA_DIM:
            # Label-free dimensionality reduction on sampled fit pixels only.
            # The sampling itself is label-stratified; not a self-supervised probe.
            torch.manual_seed(SEED)
            _,_,basis=torch.pca_lowrank(z,q=PCA_DIM,center=False,niter=2)
            p=z@basis
            pm=(p*w[:,None]).sum(0)
            ps=((p-pm).square()*w[:,None]).sum(0).sqrt().clamp_min(1e-4)
            p=(p-pm)/ps
            theta,b=linear_fit(p,y,w)
            q=(basis@(theta/ps))/sd
            models[k+'/pca32_linear']=(q,b-pm@(theta/ps)-mu@q,None)
            # Matched nonlinear readout: 32 -> 32 -> 1; same representation
            # projection, optimizer, iterations, and regularization for all stages.
            torch.manual_seed(SEED)
            mlp=nn.Sequential(nn.Linear(PCA_DIM,32),nn.GELU(),nn.Linear(32,1)).cuda()
            opt=torch.optim.AdamW(mlp.parameters(),lr=.01,weight_decay=.01)
            for _ in range(150):
                opt.zero_grad()
                loss=(F.binary_cross_entropy_with_logits(mlp(p)[:,0],y,reduction='none')*w).sum()
                loss.backward();opt.step()
            proj=(basis/ps[None,:])/sd[:,None]
            bias=-(mu@proj)-pm/ps
            models[k+'/pca32_mlp']=(proj.detach(),bias.detach(),mlp.eval())
        print('readouts fit',k,x.shape[1],flush=True)
        del x,z
    return models


@torch.inference_mode()
def score_map(t,model):
    q,b,mlp=model
    if mlp is None:
        low=F.conv2d(t.float(),q.reshape(1,-1,1,1),b.reshape(1))
        return resize(low)[0,0].cpu().numpy()
    low=F.conv2d(t.float(),q.T.contiguous()[:,:,None,None],b)
    high=resize(low)[0].permute(1,2,0).contiguous()
    return mlp(high)[...,0].cpu().numpy()


def auc(scores,labels):
    # Exact tie-aware ROC AUC; undefined if either class is absent.
    n=int(labels.sum());m=len(labels)-n
    if not n or not m:
        return None
    _,inv=np.unique(scores,return_inverse=True)
    pos=np.bincount(inv,weights=labels.astype(float))
    neg=np.bincount(inv,weights=(~labels).astype(float))
    return float((pos*(np.cumsum(neg)-.5*neg)).sum()/(n*m))


def rank_test(scores,y,eligible):
    s=scores[eligible];label=y[eligible]
    if len(s)==0:
        return dict(auc=None,n=0,positives=0,recovered=0,damaged=0,edits=0)
    k=max(1,int(.01*len(s)))
    # Tie breaking deterministic in flattened coordinate order, not GT.
    idx=np.argsort(-s,kind='stable')[:k]
    hit=int(label[idx].sum())
    return dict(auc=auc(s,label),n=len(s),positives=int(label.sum()),
                recovered=hit,damaged=k-hit,edits=k)


def assess(scores,y,views):
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite readout')
    # Among pixels where all orientations predict background, rank hidden FG.
    # Among consensus FG, rank hidden BG. Same candidates and budget per method.
    bg=~views.any(0);fg=views.all(0)
    inside=cv2.distanceTransform(y.astype(np.uint8),cv2.DIST_L2,5)
    outside=cv2.distanceTransform((~y).astype(np.uint8),cv2.DIST_L2,5)
    far=np.where(y,inside,outside)>4
    return dict(all_auc=auc(scores.ravel(),y.ravel()),
                add=rank_test(scores,y,bg),
                remove=rank_test(-scores,~y,fg),
                # Label-derived restriction used for evaluation only, not deployment.
                add_far=rank_test(scores,y,bg&far),
                remove_far=rank_test(-scores,~y,fg&far))


def summarize(rr):
    out={}
    for k in rr[0]['methods']:
        r=[v['methods'][k] for v in rr]
        result={}
        all_auc=[v['all_auc'] for v in r if v['all_auc'] is not None]
        result['all_auc']=float(np.mean(all_auc)) if all_auc else None
        for group in ('add','remove','add_far','remove_far'):
            rows=[v[group] for v in r]
            au=[v['auc'] for v in rows if v['auc'] is not None]
            s={k:sum(v[k] for v in rows) for k in ('n','positives','recovered','damaged','edits')}
            s.update(macro_auc=float(np.mean(au)) if au else None,n_auc=len(au),
                     precision=s['recovered']/s['edits'] if s['edits'] else None,
                     recall=s['recovered']/s['positives'] if s['positives'] else None)
            result[group]=s
        out[k]=result
    return out


def self_test():
    assert auc(np.array([0,1,2,3]),np.array([0,0,1,1],bool))==1
    assert auc(np.ones(4),np.array([0,0,1,1],bool))==.5
    assert auc(np.ones(4),np.ones(4,bool)) is None
    t=torch.arange(16,dtype=torch.float32).reshape(1,1,4,4)
    ids=np.array([0,100,12345,SIZE*SIZE-1])
    torch.testing.assert_close(sample_features(t,ids).ravel(),resize(t).ravel()[ids],atol=1e-5,rtol=1e-5)
    print('Stage probe sampling and tie-aware AUC tests PASS')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--split',default='dataset/ERF_s1')
    p.add_argument('--run',default='runs/erf_s1/base')
    p.add_argument('--host-root',default='../PraNet-V2/binary_seg')
    p.add_argument('--out')
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    self_test()
    if a.self_test:
        return
    if not a.out:
        p.error('--out required')
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    root=Path(a.split);run=Path(a.run);out=Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    meta=verify(root)
    if not (run/'COMPLETE').is_file():
        raise ValueError('Incomplete source-only base')
    if digest(root/'split.json')!=(run/'split.sha256').read_text().strip():
        raise ValueError('Split manifest mismatch')
    ck=run/'checkpoints/PolypPVT.pth'
    sha=digest(ck)
    if sha!=(run/'checkpoint.sha256').read_text().split()[0]:
        raise ValueError('Checkpoint mismatch')
    prov=(run/'provenance.txt').read_text().splitlines()
    if clone_commit(a.host_root)!=PIN or prov[1]!=PIN:
        raise ValueError('Host mismatch')
    if digest(Path(a.host_root)/'models/res2net50_v1b_26w_4s-3cf99910.pth')!=prov[2].split()[0]:
        raise ValueError('Pretrained hash mismatch')
    host=get_host('pranetv2',a.host_root);host.preflight()
    model=host.build()
    model.load_state_dict(torch.load(ck,map_location='cpu'))
    model.cuda().eval().requires_grad_(False)
    extractor=Extractor(model,host)
    try:
        data,y,w=fit_samples(root,extractor)
        models=fit(data,y,w)
        del data,y,w
        rr=[]
        for i,(name,y,feat,views,logits) in enumerate(rows(root/'development',extractor)):
            methods={'upright_logit':assess(logits[0],y,views),
                     'mean_view_logit':assess(logits.mean(0),y,views)}
            for k,m in models.items():
                layer=k.split('/')[0]
                methods[k]=assess(score_map(feat[layer],m),y,views)
            rr.append(dict(image=name,area=float(y.mean()),methods=methods))
            if (i+1)%20==0:
                print('development',i+1,flush=True)
    finally:
        extractor.close()
    if len(rr)!=len(meta['parts']['development']):
        raise ValueError('Development coverage mismatch')
    summary=summarize(rr)
    payload=dict(checkpoint_sha256=sha,split_sha256=digest(root/'split.json'),
                 code_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                 grouped=meta['grouped'],n=len(rr),summary=summary,per_image=rr,
                 scope='Exploratory direct FG/BG readouts; no backbone updates. Rank tests conditional on consensus; far bands use GT for evaluation only. Negative probe does not establish information absence.')
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    def f(x):
        return 'NA' if x is None else f'{100*x:6.2f}'
    print('method                              all AUC  add AUC  add prec  rem AUC  rem prec  far add AUC  far rem AUC')
    for k,v in summary.items():
        print(f"{k:35s}",f(v['all_auc']),f(v['add']['macro_auc']),f(v['add']['precision']),
              f(v['remove']['macro_auc']),f(v['remove']['precision']),
              f(v['add_far']['macro_auc']),f(v['remove_far']['macro_auc']))

if __name__=='__main__':
    main()

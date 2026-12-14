"""Run from Polyp-PVT root. --self-test requires only NumPy.
Exploratory frozen ERF probe. All distances in 352-grid pixels.
"""
import numpy as np
import hashlib, json, argparse
from pathlib import Path

N=8192
CATS=('preserved','mixed_loss','shared_loss','recovered','upstream','tie')
def classify(e,g):
    if e.shape!=g.shape or e.shape[0]!=3 or not (np.isfinite(e).all() and np.isfinite(g).all()):
        raise ValueError('invalid margins')
    ok=(e>0).all(0)
    count=(g>0).sum(0)
    c=np.select([((e==0)|(g==0)).any(0),ok&(count==3),ok&(count==0),ok,(count==3)],
                [5,0,2,1,3],default=4)
    return c

def sample(y,name):
    rng=np.random.default_rng(int(hashlib.sha256(name.encode()).hexdigest()[:16],16))
    return tuple(rng.choice(np.flatnonzero(mask),N,replace=True) for mask in (y,~y))

def margins(score,i,j):
    a=score.reshape(len(score),-1)
    return a[:,i]-a[:,j]

def counts(c,fn,fp,far):
    return {k:dict(n=int(q.sum()),fn=int(fn[q].sum()),fp=int(fp[q].sum()),
                   far_fg=int(far[q].sum()),far_fn=int((far&fn)[q].sum()))
            for k,q in zip(CATS,[c==i for i in range(6)])}

def matched(e,g,fn,fp):
    # Among upright losses, contrast mixed vs shared at similar upright
    # encoder and transformed margins. No final predictions used for matching.
    c=classify(e,g)
    valid=((c==1)|(c==2))&(g[0]<0)
    if not valid.any(): return [0,0,0,0,0]
    def bins(v):
        return np.searchsorted(np.quantile(v[valid],[.25,.5,.75]),v)
    b=4*bins(e[0])+bins(g[0])
    out=np.zeros(5)
    for t in np.unique(b[valid]):
        a=valid&(b==t)&(c==1); z=valid&(b==t)&(c==2)
        w=min(a.sum(),z.sum())
        if w: out+=w*np.array([1,fn[a].mean(),fn[z].mean(),fp[a].mean(),fp[z].mean()])
    return out.tolist()

def test():
    e=np.ones((3,6)); e[0,3:5]=-1
    g=np.ones_like(e);g[1,1]=-1;g[:,2]=-1;g[:,4]=-1;g[0,5]=0
    assert classify(e,g).tolist()==list(range(6))
    assert np.array_equal(classify(e[::-1],g[::-1]),np.arange(6))
    g[0,1]=-1
    f=np.arange(6)==2
    assert matched(e,g,f,~f)==[1,0,1,1,0]
    assert sum(v['n'] for v in counts(classify(e,g),f,f,f).values())==6
    y=np.eye(9,dtype=bool); i,j=sample(y,'a')
    assert y.ravel()[i].all() and not y.ravel()[j].any()
    x=np.arange(81).reshape(9,9)
    a=np.stack([x,x[:,::-1][:,::-1],x[::-1][::-1]])
    assert (classify(margins(a,i,j),margins(a,i,j))!=1).all()
    print('NumPy diagnostic tests passed')

if __name__=='__main__':
    import sys
    if '--self-test' in sys.argv:
        test()
        sys.exit(0)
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
        multi=getattr(self,'multi',False)
        if multi: upright=[]
        for i,dims in enumerate(tuple(VIEWS)+( ((),) if multi else () )):
            self.features.clear()
            h=self.host.heads(self.model(x.flip(dims) if dims else x))
            z=self.host.logit(h)
            if dims:
                z=z.flip(dims)
            z=resize(z)[0,0]
            logits.append(z.cpu().numpy())
            pp.append(norm(z.sigmoid().cpu().numpy()))
            if multi:
                if set(self.features)!=set(LAYERS): raise ValueError('Missing layer')
                upright.append({k:(v.flip(dims) if dims else v) for k,v in self.features.items() if k.startswith(('backbone.layer','rfb'))})
            elif i==0:
                if set(self.features)!=set(LAYERS):
                    raise ValueError('Missing expected layers')
                upright={k:(F.relu(v) if k.startswith('ra') else v) for k,v in self.features.items()}
                upright['layer1_down8']=F.avg_pool2d(upright['backbone.layer1'],2)
                upright['rgb']=x
                upright['head_logits']=torch.cat(h[:4]+h[4:],dim=1)
        if multi and not np.allclose(logits[0],logits[3],atol=1e-5,rtol=1e-5):
            raise ValueError('unstable repeated upright')
        return upright,np.stack(pp[:3])>=.5,np.stack(logits[:3])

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


def measure(name,y,feat,views,models):
    i,j=sample(y,name)
    fg=views.reshape(3,-1)
    fn=~fg[0,i];fp=fg[0,j]
    shared_fn=~fg[:,i].any(0);shared_fp=fg[:,j].all(0)
    far=cv2.distanceTransform(y.astype(np.uint8),cv2.DIST_L2,5).ravel()[i]>4
    results={}; cache={}
    for key,model in models.items():
        layer=key.split('/')[0]
        if not layer.startswith(('backbone.layer2','backbone.layer3','backbone.layer4','rfb')): continue
        scores=np.stack([score_map(v[layer],model) for v in feat])
        cache[key]=margins(scores,i,j)
    for kind in ['full_linear','pca32_linear','pca32_mlp']:
        labels={}
        for stage in [2,3,4]:
            e=cache[f'backbone.layer{stage}/{kind}']
            g=cache[f'rfb{stage}_1/{kind}']
            c=classify(e[:3],g[:3]);labels[stage]=c
            repeat=classify(e[[0,3,0]],g[[0,3,0]])
            key=f'{stage}/{kind}'
            results[key]=dict(
                upright=counts(c,fn,fp,far), consensus=counts(c,shared_fn,shared_fp,far),
                repeat_mixed=int((repeat==1).sum()),
                repeat_sign_changes=int(((np.sign(e[0])!=np.sign(e[3]))|(np.sign(g[0])!=np.sign(g[3]))).sum()),
                matched=matched(e[:3],g[:3],fn,fp),
                upright_loss=int(((e[0]>0)&(g[0]<0)).sum()),
                upright_recovery=int(((e[0]<0)&(g[0]>0)).sum()),
                loss_by_view=[int(((e[v]>0)&(g[v]<0)).sum()) for v in range(3)],
                recovery_by_view=[int(((e[v]<0)&(g[v]>0)).sum()) for v in range(3)])
        results['3/'+kind]['joint_2_3']=np.bincount(6*labels[2]+labels[3],minlength=36).reshape(6,6).tolist()
    return dict(image=name,area=float(y.mean()),upright_fn=int((y&~views[0]).sum()),
                upright_fp=int((~y&views[0]).sum()),results=results)

def report(rr):
    out={}
    for k in rr[0]['results']:
        r=[x['results'][k] for x in rr]
        row={}
        for cat in CATS:
            nums=np.array([x['upright'][cat]['n'] for x in r])
            def rate(field,scope='upright'):
                vals=np.array([x[scope][cat][field] for x in r])
                return float(np.mean(vals[nums>0]/nums[nums>0])) if nums.any() else None
            row[cat]=dict(mean_fraction=float(nums.mean()/N),median_fraction=float(np.median(nums)/N),
                          eligible_images=int((nums>0).sum()),fn=rate('fn'),fp=rate('fp'),
                          shared_fn=rate('fn','consensus'),shared_fp=rate('fp','consensus'))
        m=np.array([x['matched'] for x in r]);m=m[m[:,0]>0]
        row['matched_images']=len(m)
        row['matched_weight']=int(m[:,0].sum())
        for a,b,field in [(1,2,'fn'),(3,4,'fp')]:
            if len(m):
                delta=(m[:,a]-m[:,b])/m[:,0]
                ci=np.percentile(np.random.default_rng(173).choice(delta,(5000,len(m))).mean(1),[2.5,97.5])
                row['mixed_minus_shared_'+field]=[float(delta.mean()),*ci.tolist()]
        row['repeat_mixed']=sum(x['repeat_mixed'] for x in r)
        row['repeat_sign_changes']=sum(x['repeat_sign_changes'] for x in r)
        out[k]=row
        print(k,'mixed/shared %',round(100*row['mixed_loss']['mean_fraction'],3),
              round(100*row['shared_loss']['mean_fraction'],3),'matched images',len(m),
              'repeat sign changes',row['repeat_sign_changes'])
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--split',default='dataset/ERF_s1')
    p.add_argument('--run',default='runs/erf_s1/base')
    p.add_argument('--host-root',default='../PraNet-V2/binary_seg')
    p.add_argument('--out',default='runs/cross_orientation_s1.json')
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    test()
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
    if tuple(VIEWS)!=((),(-1,),(-2,)): raise ValueError('Unexpected orientations')
    if digest(root/'split.json')!='7f94dc08a8c28d0086b45880a5c47292c5f01ff02bf6716a7b86ce07dfc1b443':
        raise ValueError('Different audited split')
    host=get_host('pranetv2',a.host_root);host.preflight()
    model=host.build()
    model.load_state_dict(torch.load(ck,map_location='cpu'))
    model.cuda().eval().requires_grad_(False)
    extractor=Extractor(model,host)
    try:
        data,y,w=fit_samples(root,extractor)
        models=fit(data,y,w)
        del data,y,w
        extractor.multi=True
        rr=[]
        for i,(name,y,feat,views,logits) in enumerate(rows(root/'development',extractor)):
            rr.append(measure(name,y,feat,views,models))
            if (i+1)%10==0: print('development',i+1,flush=True)
    finally:
        extractor.close()
    if sorted(x['image'] for x in rr)!=sorted(x[0] for x in meta['parts']['development']):
        raise ValueError('Development identity mismatch')
    payload=dict(n=len(rr),checkpoint_sha256=sha,original_checkpoint=sha=='52809bfa9a0000527ffdd2c21db8d6827b9ffe212a5458bbaf12f5991a878ac8',
        split_sha256=digest(root/'split.json'),script_sha256=digest(Path(__file__)),
        commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        categories=CATS,views=['upright','horizontal','vertical'],pairs_per_image=N,
        scope='Exploratory image macro. Uniform GT foreground/background pairs with replacement. FN and FP are endpoint rates. Matched fields are weight, mixed FN, shared FN, mixed FP, shared FP weighted sums. Intervals are paired image bootstrap. Recovery means all RFB views correct after at least one upstream error. Ties separate.',
        grouped=meta['grouped'],summary=report(rr),per_image=rr)
    out.parent.mkdir(parents=True,exist_ok=True)
    data=json.dumps(payload,allow_nan=False)
    with out.open('x') as handle: handle.write(data)
    print('Saved',out,'original checkpoint',payload['original_checkpoint'])
if __name__=='__main__': main()


"""Exploratory source-validation cross-fitting, never reads benchmark datasets.

All candidate rules preserve agreement pixels. Fit only on other folds' disagreement
pixels; test on unseen images (or groups when --groups CSV is supplied). This is
not independent confirmation: the frozen checkpoint was selected on this validation set.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from hosts import get_host
from utils.dataloader import test_dataset
from eloc_results import pairs, digest
from probe_flip_robustness import dice, norm, VIEWS


def assign_folds(names, group_file, k=5):
    if group_file:
        with open(group_file, newline='') as f:
            records = list(csv.DictReader(f))
        mapping = {r['image']: r['group'] for r in records}
        if len(mapping) != len(records) or set(mapping) != set(names) or not all(mapping.values()):
            raise ValueError('Groups CSV requires one image,group row per validation image')
    else:
        mapping = {n:n for n in names}
    groups = sorted(set(mapping.values()), key=lambda s:hashlib.sha256(s.encode()).hexdigest())
    if len(groups) < k:
        raise ValueError('Too few independent groups for 5 folds')
    fold = {g:i % k for i,g in enumerate(groups)}
    return {n:fold[mapping[n]] for n in names}


def feature_maps(p, rgb, disagreement):
    # p: normalized aligned probabilities at original mask resolution.
    # Spatial neighborhood is measured relative to the 352 model input.
    a = torch.from_numpy(p)[None].float().cuda()
    h,w = p.shape[-2:]
    reduced = F.interpolate(a, (352,352), mode='bilinear', align_corners=False)
    pooled = []
    for kernel in (5, 15):
        local = F.avg_pool2d(reduced, kernel, 1, kernel//2, count_include_pad=False)
        pooled.append(F.interpolate(local, (h,w), mode='bilinear', align_corners=False)[0])
    g = (rgb * rgb.new_tensor([.299,.587,.114])[None,:,None,None]).sum(1,keepdim=True)
    local = F.avg_pool2d(g, 15, 1, 7, count_include_pad=False)
    std = (F.avg_pool2d(g.square(),15,1,7,count_include_pad=False)-local.square()).clamp_min(0).sqrt()
    detail = torch.cat([g, g-local, std], dim=1)
    detail = F.interpolate(detail, (h,w), mode='bilinear', align_corners=False)[0]
    # Keep ordered I/H/V evidence and distinguish neighborhood context from RGB.
    spatial = torch.cat([a[0], *pooled, detail], dim=0).cpu().numpy()
    return spatial[:,disagreement].T.copy()


@torch.inference_mode()
def extract(a):
    run = Path(a.run)
    if not (run/'COMPLETE').is_file():
        raise ValueError('Incomplete run')
    ck = run/'checkpoints/PolypPVT.pth'
    sha = digest(ck)
    if sha != (run/'checkpoint.sha256').read_text().split()[0]:
        raise ValueError('Checkpoint digest mismatch')
    root = Path('dataset/ValidationDataset')
    manifest = json.loads((run/'manifest.json').read_text())
    if [list(r) for r in pairs(root)] != manifest['validation']:
        raise ValueError('Validation manifest mismatch')
    masks = root/'masks' if (root/'masks').is_dir() else root/'gt'
    loader = test_dataset(str(root/'images')+'/',str(masks)+'/',352)
    host = get_host('pranetv2', a.host_root)
    host.preflight()
    model = host.build()
    model.load_state_dict(torch.load(ck,map_location='cpu'))
    model.cuda().eval()
    mu = torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    std = torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    rows = []
    for i in range(loader.size):
        x,gt,name = loader.load_data()
        y = np.asarray(gt)>128
        x=x.cuda()
        pp=[]
        for dims in VIEWS:
            z=host.logit(host.heads(model(x.flip(dims) if dims else x)))
            if dims:
                z=z.flip(dims)
            p=F.interpolate(z,size=y.shape,mode='bilinear',align_corners=False).sigmoid()[0,0].cpu().numpy()
            if not np.isfinite(p).all():
                raise ValueError('Nonfinite probability')
            pp.append(norm(p))
        p=np.stack(pp)
        hard=p>=.5
        dis=hard.any(0)!=hard.all(0)
        # For agreeing pixels all selectors are fixed; record exact sufficient counts.
        fixed=hard[0] & ~dis
        base=dict(tp=int((fixed & y).sum()), pred=int(fixed.sum()), gt=int(y.sum()))
        feats=feature_maps(p,(x*std+mu).clamp(0,1),dis)
        rows.append(dict(name=name, area=float(y.mean()), base=base, X=feats, y=y[dis].copy(),
                         upright=hard[0][dis].copy(), H=hard[1][dis].copy(), V=hard[2][dis].copy(),
                         majority=(hard.sum(0)>=2)[dis], mean=(p.mean(0)>=.5)[dis],
                         union=hard.any(0)[dis], intersection=hard.all(0)[dis]))
        # Count-based calculation must exactly reproduce the ordinary upright Dice.
        assert abs(score(rows[-1],rows[-1]['upright'])-dice(hard[0],y))<1e-9
        if (i+1)%20==0:
            print('Extracted',i+1,'/',loader.size,flush=True)
    return rows,sha


def score(row, pred):
    base=row['base']
    tp=base['tp']+int(np.count_nonzero(pred & row['y']))
    n=base['pred']+int(np.count_nonzero(pred))
    return (2*tp+1e-8)/(n+base['gt']+1e-8)


def fit(rows, cols):
    rng=np.random.default_rng(41)
    xs=[]; ys=[]; weights=[]
    for r in rows:
        n=len(r['y'])
        if n==0:
            continue
        ids=rng.choice(n,min(n,2048),replace=False)
        xs.append(r['X'][ids,:cols])
        ys.append(r['y'][ids])
        weights.append(np.full(len(ids),1/len(ids),np.float32))
    if not xs:
        raise ValueError('No training disagreement pixels')
    X=torch.from_numpy(np.concatenate(xs)).float()
    y=torch.from_numpy(np.concatenate(ys)).float()
    weights=torch.from_numpy(np.concatenate(weights))
    weights/=weights.sum()
    if y.min()==y.max():
        raise ValueError('Training disagreement labels have only one class')
    mu=(X*weights[:,None]).sum(0)
    scale=((X-mu).square()*weights[:,None]).sum(0).sqrt().clamp_min(1e-4)
    X=(X-mu)/scale
    w=torch.zeros(cols,requires_grad=True)
    b=torch.zeros((),requires_grad=True)
    opt=torch.optim.LBFGS([w,b],max_iter=80,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad()
        loss=(F.binary_cross_entropy_with_logits(X@w+b,y,reduction='none')*weights).sum()+.001*w.square().sum()
        loss.backward()
        return loss
    opt.step(closure)
    return (mu.detach().numpy(),scale.detach().numpy(),w.detach().numpy(),float(b.detach()))


def predict_logit(row, model, cols):
    mu,scale,w,b=model
    return ((row['X'][:,:cols]-mu)/scale)@w+b


def selective_edit(upright, logit, threshold):
    # Logistic model's score is not assumed calibrated. Edit only where its
    # signed evidence for changing the current label exceeds a fixed margin.
    margin = np.log(threshold/(1-threshold))
    edit = np.where(upright, logit < -margin, logit >= margin)
    return np.logical_xor(upright, edit)


EDIT_THRESHOLDS = (.60, .70, .80, .90, .95)


def run(a):
    out=Path(a.out)
    if out.exists():
        raise SystemExit('Refusing to overwrite '+str(out))
    torch.set_num_threads(2)
    rows,sha=extract(a)
    folds=assign_folds([r['name'] for r in rows],a.groups)
    rules=('upright','H','V','majority','mean','union','intersection','oracle')
    records=[]
    for fold in range(5):
        train=[r for r in rows if folds[r['name']]!=fold]
        held=[r for r in rows if folds[r['name']]==fold]
        models={key:fit(train,cols) for key,cols in [('prob_only',3),('spatial_rgb',12)]}
        for r in held:
            preds={k:r[k] for k in rules if k!='oracle'}
            preds['oracle']=r['y']
            for key,cols in [('prob_only',3),('spatial_rgb',12)]:
                logits=predict_logit(r,models[key],cols)
                preds[key]=logits>=0
                if a.selective:
                    for threshold in EDIT_THRESHOLDS:
                        preds[f'{key}_edit_{threshold:.2f}']=selective_edit(r['upright'],logits,threshold)
            scores={key:float(score(r,p)) for key,p in preds.items()}
            assert scores['oracle']+1e-9>=max(scores.values())
            corrected={key:int(((p==r['y']) & (r['upright']!=r['y'])).sum()) for key,p in preds.items()}
            harmed={key:int(((p!=r['y']) & (r['upright']==r['y'])).sum()) for key,p in preds.items()}
            directional={}
            if a.selective:
                for key,pred in preds.items():
                    add=pred & ~r['upright']
                    remove=~pred & r['upright']
                    directional[key]={'fn_recovered':int((add & r['y']).sum()),
                                      'fp_created':int((add & ~r['y']).sum()),
                                      'fp_removed':int((remove & ~r['y']).sum()),
                                      'fn_created':int((remove & r['y']).sum())}
                    d=directional[key]
                    assert d['fn_recovered']+d['fp_removed']==corrected[key]
                    assert d['fp_created']+d['fn_created']==harmed[key]
            records.append(dict(image=r['name'],fold=fold,area=r['area'],scores=scores,corrected=corrected,harmed=harmed,directional=directional))
        print('Fold',fold,'fit images',len(train),'held-out images',len(held),flush=True)
    keys=list(records[0]['scores'])
    def aggregate(rr):
        if not rr:
            return None
        return {k:float(np.mean([r['scores'][k] for r in rr])) for k in keys}
    all_scores=aggregate(records)
    groups={'all':all_scores,'small':aggregate([r for r in records if r['area']<=.02]),
            'larger':aggregate([r for r in records if r['area']>.02]),
            'by_fold':{str(f):aggregate([r for r in records if r['fold']==f]) for f in range(5)}}
    fixed_best=max(all_scores[k] for k in rules if k!='oracle')
    # Prespecified exploratory feasibility margin, not statistical confirmation.
    gate={k:bool(all_scores[k]-fixed_best>=.005) for k in ('prob_only','spatial_rgb')}
    payload=dict(checkpoint_sha256=sha,grouped=bool(a.groups),metric='normalized hard Dice at .5',
                 validation_reuse=True,summary=groups,gate_margin=.005,
                 gate_vs_best_fixed_rule=gate,per_image=records)
    if a.selective:
        oracle_count=sum(r['corrected']['oracle'] for r in records)
        total_pixels=sum(r['corrected']['oracle']+r['harmed']['oracle'] for r in records)
        assert oracle_count==total_pixels
        report={}
        for key in keys:
            c=sum(r['corrected'][key] for r in records)
            h=sum(r['harmed'][key] for r in records)
            d={k:sum(r['directional'][key][k] for r in records) for k in
               ('fn_recovered','fp_created','fp_removed','fn_created')}
            report[key]=dict(corrected=c,damaged=h,net=c-h,
                             precision=c/(c+h) if c+h else None,
                             recall=c/oracle_count if oracle_count else None,
                             delta_dice=all_scores[key]-all_scores['upright'],
                             **d)
        payload['selective_edit_thresholds']=list(EDIT_THRESHOLDS)
        payload['selective_edit_diagnostics']=report
        payload['selective_note']='Exploratory fixed threshold sweep, not calibrated confidence or independent threshold selection. No threshold chosen.'
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in payload.items() if k!='per_image'},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--host-root',default='../PraNet-V2/binary_seg')
    p.add_argument('--groups',help='optional CSV image,group for patient/video-grouped folds')
    p.add_argument('--selective',action='store_true',help='fixed conservative-edit threshold sweep and directional damage accounting')
    run(p.parse_args())

"""Source-validation feasibility probe, not a new segmentation method.

Fit separate FN/FP logistic probes to held-out-image or group folds. Compare
prediction/RGB evidence against identical evidence plus frozen upright encoder
and decoder features. Unlike the previous selector, agreement pixels may be
edited. No benchmark data, no backbone training, no threshold tuning.
"""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from eloc_results import pairs, digest
from hosts import get_host
from utils.dataloader import test_dataset
from probe_flip_robustness import norm, dice, VIEWS
from probe_view_selector import assign_folds

LAYERS = ('backbone.layer1', 'rfb2_1', 'rfb3_1', 'rfb4_1')
GRID = (88, 88)
THRESHOLDS = (.5, .7, .9)
SAMPLES = 512
REG = .01


def resize(x, shape):
    return F.interpolate(x, size=shape, mode='bilinear', align_corners=False)


def sample_grid(grid, shape, ids):
    h, w = shape
    yy, xx = np.divmod(ids, w)
    xy = np.stack([2*(xx+.5)/w-1, 2*(yy+.5)/h-1], axis=-1)
    xy = torch.from_numpy(xy.astype(np.float32))[None,None]
    x = torch.from_numpy(grid.astype(np.float32, copy=False))[None]
    return F.grid_sample(x, xy, mode='bilinear', padding_mode='border',
                         align_corners=False)[0,:,0,:].T.contiguous().numpy()


def self_test():
    rng = np.random.default_rng(7)
    grid = rng.normal(size=(5,7,9)).astype(np.float32)
    shape = (13,17)
    ids = rng.choice(np.prod(shape), 50, replace=False)
    expected = resize(torch.from_numpy(grid)[None], shape)[0].flatten(1).T.numpy()[ids]
    np.testing.assert_allclose(sample_grid(grid, shape, ids),expected,atol=3e-6)
    y = np.array([[True,False],[True,False]])
    upright = np.array([[False,True],[True,False]])
    alt = np.stack([upright, y, upright])
    counts = accounting(upright, y, y, alt)
    assert counts['fn_recovered']==1 and counts['fp_removed']==1
    assert counts['complementary_corrected']==2 and counts['shared_corrected']==0
    assert counts['damaged']==0
    shared = accounting(upright, y, y, np.repeat(upright[None],3,axis=0))
    assert shared['shared_corrected']==2 and shared['complementary_corrected']==0
    print('Feature sampling and error-accounting self-test PASS')


@torch.inference_mode()
def extract(a, cache):
    run = Path(a.run)
    if not (run/'COMPLETE').is_file():
        raise ValueError('Incomplete run')
    ck = run/'checkpoints/PolypPVT.pth'
    sha = digest(ck)
    if sha != (run/'checkpoint.sha256').read_text().split()[0]:
        raise ValueError('Checkpoint digest mismatch')
    root = Path('dataset/ValidationDataset')
    manifest = json.loads((run/'manifest.json').read_text())
    actual = pairs(root)
    if [list(r) for r in actual] != manifest['validation']:
        raise ValueError('Validation manifest mismatch')
    masks = root/'masks' if (root/'masks').is_dir() else root/'gt'
    loader = test_dataset(str(root/'images')+'/',str(masks)+'/',352)
    if loader.size != len(actual):
        raise ValueError('Validation loader coverage mismatch')
    host = get_host('pranetv2', a.host_root)
    host.preflight()
    model = host.build()
    model.load_state_dict(torch.load(ck,map_location='cpu'))
    model.cuda().eval()
    modules = dict(model.named_modules())
    captured = {}
    handles = []
    def hook(name):
        def save(_, __, output):
            captured[name] = output.detach()
        return save
    for name in LAYERS:
        if name not in modules:
            raise ValueError('Missing pinned PraNet-V2 feature layer '+name)
        handles.append(modules[name].register_forward_hook(hook(name)))
    mu = torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    std = torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    records=[]
    try:
        for i in range(loader.size):
            x,gt,name=loader.load_data()
            y=np.asarray(gt)>128
            x=x.cuda()
            pp=[]
            for vi,dims in enumerate(VIEWS):
                captured.clear()
                heads=host.heads(model(x.flip(dims) if dims else x))
                z=host.logit(heads)
                if vi==0:
                    if set(captured)!=set(LAYERS):
                        raise RuntimeError('Feature hooks incomplete')
                    if [captured[k].shape[1] for k in LAYERS]!=[256,32,32,32]:
                        raise RuntimeError('Unexpected feature channel layout')
                    rgb=resize((x*std+mu).clamp(0,1),GRID)
                    features=torch.cat([rgb]+[resize(captured[k].float(),GRID) for k in LAYERS],dim=1)
                    grid=features[0].cpu().numpy().astype(np.float16)
                    if not np.isfinite(grid).all():
                        raise RuntimeError('Nonfinite cached feature')
                if dims:
                    z=z.flip(dims)
                p=resize(z,y.shape).sigmoid()[0,0].cpu().numpy()
                if not np.isfinite(p).all():
                    raise RuntimeError('Nonfinite probability')
                pp.append(norm(p))
            p=np.stack(pp).astype(np.float32)
            path=cache/f'{i:04d}.npz'
            np.savez(path,p=p,y=y,grid=grid)
            records.append(dict(name=name,path=path,area=float(y.mean())))
            if (i+1)%20==0:
                print('Cached',i+1,'/',loader.size,flush=True)
    finally:
        for handle in handles:
            handle.remove()
    return records,sha


def training_samples(records):
    # Stratify by original label and correctness, using inverse sampling weights
    # to restore each image's original conditional error prevalence. Each image
    # contributes equal total weight per available editing direction.
    rng=np.random.default_rng(41)
    data={0:[],1:[]}
    for r in records:
        with np.load(r['path']) as f:
            p,y,grid=f['p'],f['y'],f['grid']
        upright=p[0]>=.5
        for base in (0,1):
            eligible=upright==base
            n=int(eligible.sum())
            if not n:
                continue
            for err in (0,1):
                ids=np.flatnonzero(eligible & ((y!=upright)==err))
                count=len(ids)
                if not count:
                    continue
                sampled=rng.choice(ids,min(count,SAMPLES),replace=False)
                X=np.concatenate([p.reshape(3,-1)[:,sampled].T,
                                  sample_grid(grid,y.shape,sampled)],axis=1)
                data[base].append((X,np.full(len(sampled),err,np.float32),
                    np.full(len(sampled),count/(n*len(sampled)),np.float32)))
    return data


def fit(parts, cols):
    X=torch.from_numpy(np.concatenate([x[:,:cols] for x,_,_ in parts])).float()
    y=torch.from_numpy(np.concatenate([y for _,y,_ in parts]))
    a=torch.from_numpy(np.concatenate([a for _,_,a in parts]))
    a/=a.sum()
    if y.min()==y.max():
        raise RuntimeError('No positive or negative training errors')
    mu=(X*a[:,None]).sum(0)
    std=((X-mu).square()*a[:,None]).sum(0).sqrt().clamp_min(1e-4)
    X=(X-mu)/std
    w=torch.zeros(cols,requires_grad=True)
    b=torch.zeros((),requires_grad=True)
    opt=torch.optim.LBFGS([w,b],max_iter=80,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad()
        loss=(F.binary_cross_entropy_with_logits(X@w+b,y,reduction='none')*a).sum()+REG*w.square().sum()
        loss.backward()
        return loss
    opt.step(closure)
    # Convert back to original units so the linear feature projection can be
    # computed at native feature resolution, then interpolated exactly once.
    w=(w.detach()/std)
    b=float(b.detach()-(mu*w).sum())
    return w.numpy(),b


def predict(p,grid,model):
    w,b=model
    if len(w)<3 or len(w)-3>len(grid):
        raise ValueError('Invalid fitted probe layout')
    low=np.einsum('c,chw->hw',w[3:],grid[:len(w)-3].astype(np.float32))
    low=resize(torch.from_numpy(low)[None,None],p.shape[-2:])[0,0].numpy()
    return np.einsum('c,chw->hw',w[:3],p)+low+b


def accounting(u,y,p,views):
    corrected=(p==y)&(u!=y)
    damaged=(p!=y)&(u==y)
    complementary=(views==y[None]).any(0)
    add=p&~u
    remove=~p&u
    d=dict(corrected=int(corrected.sum()),damaged=int(damaged.sum()),
           shared_corrected=int((corrected&~complementary).sum()),
           complementary_corrected=int((corrected&complementary).sum()),
           fn_recovered=int((add&y).sum()),fp_created=int((add&~y).sum()),
           fp_removed=int((remove&~y).sum()),fn_created=int((remove&y).sum()))
    assert d['corrected']==d['shared_corrected']+d['complementary_corrected']
    assert d['corrected']==d['fn_recovered']+d['fp_removed']
    assert d['damaged']==d['fn_created']+d['fp_created']
    return d


def evaluate(r,models):
    with np.load(r['path']) as f:
        p,y,grid=f['p'],f['y'],f['grid']
    views=p>=.5
    upright=views[0]
    result={'upright':dict(dice=dice(upright,y),**accounting(upright,y,upright,views))}
    for method,heads in models.items():
        fn=predict(p,grid,heads[0])
        fp=predict(p,grid,heads[1])
        for threshold in THRESHOLDS:
            margin=np.log(threshold/(1-threshold))
            add=(~upright)&(fn>=margin)
            remove=upright&(fp>=margin)
            for mode,mask in [('add',upright|add),('remove',upright&~remove),
                              ('both',(upright|add)&~remove)]:
                key=f'{method}_{mode}_{threshold:.2f}'
                result[key]=dict(dice=dice(mask,y),**accounting(upright,y,mask,views))
    # Oracle opportunities, not deployable masks.
    wrong=upright!=y
    shared=wrong&~(views==y[None]).any(0)
    return dict(image=r['name'],area=r['area'],shared_available=int(shared.sum()),
                complementary_available=int((wrong&~shared).sum()),results=result)


def aggregate(rows):
    if not rows:
        return {}
    out={}
    baseline=np.mean([r['results']['upright']['dice'] for r in rows])
    for key in rows[0]['results']:
        rr=[r['results'][key] for r in rows]
        d={k:sum(r[k] for r in rr) for k in rr[0] if k!='dice'}
        d['dice']=float(np.mean([r['dice'] for r in rr]))
        d['delta_dice']=float(d['dice']-baseline)
        d['net']=d['corrected']-d['damaged']
        n=d['corrected']+d['damaged']
        d['precision']=d['corrected']/n if n else None
        for typ in ('shared','complementary'):
            available=sum(r[typ+'_available'] for r in rows)
            d[typ+'_recall']=d[typ+'_corrected']/available if available else None
        out[key]=d
    return out


def run(a):
    self_test()
    torch.set_num_threads(2)
    out=Path(a.out)
    if out.exists():
        raise SystemExit('Refusing to overwrite '+str(out))
    out.parent.mkdir(parents=True,exist_ok=True)
    # Cache only source-validation data and delete it even after errors.
    with tempfile.TemporaryDirectory(prefix='feature_cache_',dir=out.parent) as tmp:
        records,sha=extract(a,Path(tmp))
        folds=assign_folds([r['name'] for r in records],a.groups)
        rows=[]
        for fold in range(5):
            train=[r for r in records if folds[r['name']]!=fold]
            test=[r for r in records if folds[r['name']]==fold]
            samples=training_samples(train)
            models={}
            for method,cols in [('prob_rgb',6),('features',358)]:
                models[method]={base:fit(samples[base],cols) for base in (0,1)}
            del samples
            for r in test:
                row=evaluate(r,models)
                row['fold']=fold
                rows.append(row)
            print('Fold',fold,'fit',len(train),'evaluated',len(test),flush=True)
    summary=aggregate(rows)
    # Single primary, fixed threshold and symmetric edit policy; other
    # thresholds/directions are descriptive, not a post-hoc winner selection.
    target=summary['features_both_0.50']
    matched=summary['prob_rgb_both_0.50']
    gate=bool(target['delta_dice']>=.005 and target['dice']-matched['dice']>=.005
              and target['net']>0 and target['shared_corrected']>0)
    payload=dict(checkpoint_sha256=sha,metric='normalized hard Dice at .5',
                 grouped=bool(a.groups),validation_reuse=True,layers=LAYERS,
                 thresholds=THRESHOLDS,primary='features_both_0.50',gate=gate,
                 summary=summary,small=aggregate([r for r in rows if r['area']<=.02]),
                 by_fold={str(i):aggregate([r for r in rows if r['fold']==i]) for i in range(5)},
                 per_image=rows)
    out.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    print('method                         dice     delta     recovered     damaged       shared')
    for k,v in summary.items():
        print(f"{k:28s} {100*v['dice']:8.3f} {100*v['delta_dice']:+8.3f} {v['corrected']:12d} {v['damaged']:12d} {v['shared_corrected']:12d}")
    print('Exploratory primary gate:',gate)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run')
    p.add_argument('--out')
    p.add_argument('--host-root',default='../PraNet-V2/binary_seg')
    p.add_argument('--groups',help='optional CSV image,group')
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if a.self_test:
        self_test()
    elif a.run and a.out:
        run(a)
    else:
        p.error('--run and --out required')

#!/usr/bin/env python3
"""CPU-only final FCT diagnostics on existing local HDF5 caches.
No checkpoint loads, no model updates, no test data. Output compact per-seed JSON.
Requires numpy, scipy, h5py. Run --self-test before processing caches.
"""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import h5py
from scipy.ndimage import label
from scipy.special import expit

BUDGETS = (.005, .01, .05, .10, .25)
THRESHOLDS = (.10, .25, .50, .75, .90, 1.0)
SIZE_BINS = ((1,10), (11,50), (51,200), (201,None))
DEV_SPLITS = {'train', 'val', 'validation', 'TrainDataset', 'ValidationDataset'}


def seed_for(*parts):
    return int.from_bytes(hashlib.sha256('|'.join(map(str, parts)).encode()).digest()[:8], 'little')


def exact_topk(scores, k, tie_order):
    """Exactly k selected; deterministic shared tie ordering, independent of labels."""
    flat = np.asarray(scores, dtype=np.float64).ravel()
    order = np.asarray(tie_order).ravel()
    if flat.size != order.size or not np.isfinite(flat).all():
        raise ValueError('invalid selection scores or tie order')
    if not 0 <= k <= flat.size:
        raise ValueError('invalid k')
    out = np.zeros(flat.size, dtype=bool)
    if k == 0:
        return out.reshape(scores.shape)
    if k == flat.size:
        return np.ones(scores.shape, dtype=bool)
    cutoff = np.partition(flat, flat.size-k)[flat.size-k]
    out = flat > cutoff
    ties = np.flatnonzero(flat == cutoff)
    remaining = k - int(out.sum())
    if remaining:
        if remaining == len(ties):
            out[ties] = True
        else:
            pick = np.argpartition(order[ties], remaining-1)[:remaining]
            out[ties[pick]] = True
    assert int(out.sum()) == k
    return out.reshape(scores.shape)


def bce(gt, probability, logits=None):
    """Stable BCE; prefer original cached logits, not normalized predictions."""
    if logits is not None:
        z = np.asarray(logits, dtype=np.float64)
        return np.logaddexp(0, np.where(gt, -z, z))
    p = np.clip(np.asarray(probability, dtype=np.float64), 1e-12, 1-1e-12)
    return np.where(gt, -np.log(p), -np.log1p(-p))


def normalize(x):
    span = x.max() - x.min()
    return (x-x.min())/span if span else np.zeros_like(x)


def add_counts(acc, key, **kw):
    row = acc.setdefault(key, defaultdict(int))
    for name, value in kw.items():
        row[name] += int(value)


def structural_counts(error, correct_H, correct_V, acc, error_type):
    """4-connected original error components. Recovery is union area, not any-pixel hit."""
    labels, n = label(error)
    if n == 0:
        return
    ids = labels.ravel()
    area = np.bincount(ids, minlength=n+1)[1:]
    h = np.bincount(ids[correct_H.ravel()], minlength=n+1)[1:]
    v = np.bincount(ids[correct_V.ravel()], minlength=n+1)[1:]
    union = np.bincount(ids[(correct_H | correct_V).ravel()], minlength=n+1)[1:]
    assert np.all(union <= area)
    for lo, hi in SIZE_BINS:
        keep = (area >= lo) & ((area <= hi) if hi is not None else True)
        a, u = area[keep], union[keep]
        fields = dict(components=len(a), original_pixels=a.sum(), recovered_H=h[keep].sum(),
                      recovered_V=v[keep].sum(), recovered_union=u.sum(), residual_pixels=(a-u).sum(),
                      any_recovery=(u>0).sum())
        for t in THRESHOLDS:
            fields[f'recovery_ge_{int(t*100)}pct'] = (u >= t*a).sum()
        add_counts(acc, f'{error_type}/{lo}-{hi or "inf"}', **fields)


def process_image(group, name, selection, structural):
    p = {v: np.asarray(group[f'prob_{v}'][:], dtype=np.float64).squeeze() for v in 'IHV'}
    gt = np.asarray(group['gt_mask'][:]).squeeze() > .5
    if gt.ndim != 2 or any(x.shape != gt.shape for x in p.values()):
        raise ValueError(f'{name}: invalid mask shape')
    if any(not np.isfinite(x).all() or x.min()<0 or x.max()>1 for x in p.values()):
        raise ValueError(f'{name}: invalid cached probabilities')
    zs = {v: np.asarray(group[f'logit_{v}'][:], dtype=np.float64).squeeze()
          if f'logit_{v}' in group else None for v in 'IHV'}
    for v, z in zs.items():
        if z is not None:
            if z.shape != gt.shape or not np.isfinite(z).all():
                raise ValueError(f'{name}: invalid logits {v}')
            if not np.allclose(expit(z), p[v], atol=5e-4, rtol=1e-3):
                raise ValueError(f'{name}: cached probabilities/logits disagree for {v}; inspect normalization/provenance')
    loss = {v:bce(gt,p[v],zs[v]) for v in 'IHV'}
    wrong = {v:(p[v]>.5)!=gt for v in 'IHV'}
    structural_counts(wrong['I']&gt, ~wrong['H'], ~wrong['V'], structural, 'FN')
    structural_counts(wrong['I']&~gt, ~wrong['H'], ~wrong['V'], structural, 'FP')
    d3 = (abs(p['I']-p['H'])+abs(p['I']-p['V']))/2
    scores = {'upright':loss['I'], 'mean':(loss['I']+loss['H']+loss['V'])/3,
              'worst':np.maximum.reduce(list(loss.values())), 'soft_disagreement':d3,
              'hard_disagreement':((p['I']>.5)!=(p['H']>.5)).astype(float)*.5+((p['I']>.5)!=(p['V']>.5)).astype(float)*.5,
              'combined':normalize(loss['I'])+normalize(d3)}
    outcomes = {'original_error':wrong['I'], 'correctable_original_error':wrong['I']&(~wrong['H']|~wrong['V']),
                'shared_error':wrong['I']&wrong['H']&wrong['V']}
    order = np.random.default_rng(seed_for(name)).permutation(gt.size).reshape(gt.shape)
    # Same-image, all-view outcomes are descriptive; they are not independent prediction targets.
    def evaluate(scope, maps, targets, candidate):
        n = int(candidate.sum())
        if not n: return
        eligible_order = order[candidate]
        for frac in BUDGETS:
            k = max(1, int(n*frac))
            for method, score in maps.items():
                selected = exact_topk(score[candidate], k, eligible_order)
                for outcome, y in targets.items():
                    yy = y[candidate]
                    add_counts(selection, f'{scope}/{frac:g}/{method}/{outcome}',
                               images=1, candidate_pixels=n, selected_pixels=k,
                               positive_pixels=yy.sum(), true_positives=yy[selected].sum())
    evaluate('all_views_descriptive',scores,outcomes,np.ones_like(gt))
    # Held-out orientation: score from I and one reflection, target the other.
    # Both directions are reported separately; no fit or tuning on the target.
    for observed, heldout in [('H','V'),('V','H')]:
        d2 = abs(p['I']-p[observed])
        maps = {'upright':loss['I'], 'mean':(loss['I']+loss[observed])/2,
                'worst':np.maximum(loss['I'],loss[observed]), 'soft_disagreement':d2,
                'combined':normalize(loss['I'])+normalize(d2),
                'other_supervised':loss[observed]}
        evaluate(f'heldout_{heldout}_original_errors',maps,{'other_recovers':~wrong[heldout]},wrong['I'])
        evaluate(f'heldout_{heldout}_original_correct',maps,{'other_fails':wrong[heldout]},~wrong['I'])
    return all(z is not None for z in zs.values())


def ratio(a,b):
    return a/b if b else None


def finalize_selection(acc):
    out={}
    for key,r in acc.items():
        tp,p,n,k=r['true_positives'],r['positive_pixels'],r['candidate_pixels'],r['selected_pixels']
        assert 0 <= tp <= min(k,p) and k <= n and p <= n
        out[key]={**r,'actual_budget':ratio(k,n),'precision':ratio(tp,k),'recall':ratio(tp,p),
                  'enrichment':ratio(tp*n,k*p)}
    return out


def finalize_structure(acc):
    out={}
    for key,r in acc.items():
        assert r['recovered_union']+r['residual_pixels']==r['original_pixels']
        out[key]={**r,'pixel_weighted_recovery':ratio(r['recovered_union'],r['original_pixels']),
                  'component_recovery_rates':{str(int(t*100)):ratio(r[f'recovery_ge_{int(t*100)}pct'],r['components']) for t in THRESHOLDS}}
    return out


def run(path):
    result={'file':str(path),'seeds':{}}
    with h5py.File(path,'r') as f:
        for k in ('network','checkpoint_prefix','checkpoint_type','date'):
            if k in f.attrs:
                value=f.attrs[k]; result[k]=value.decode() if isinstance(value,bytes) else str(value)
        if result.get('checkpoint_type')!='val':
            raise ValueError(f'{path}: cache lacks explicit validation checkpoint provenance')
        for seed, sg in f.items():
            if not isinstance(sg,h5py.Group): raise ValueError(f'unexpected seed entry: {seed}')
            if not set(sg.keys())<=DEV_SPLITS: raise ValueError(f'non-development split in {path}/{seed}: {list(sg.keys())}')
            result['seeds'][seed]={}
            for split, imgs in sg.items():
                selection={}; structural={}; logit_count=0
                for i,(name,group) in enumerate(imgs.items(),1):
                    logit_count+=process_image(group,name,selection,structural)
                    if i%200==0: print(f'{path.name}/{seed}/{split}: {i}/{len(imgs)}',flush=True)
                result['seeds'][seed][split]={'n_images':len(imgs),'images_with_all_logits':logit_count,
                     'selection':finalize_selection(selection),'structure':finalize_structure(structural)}
    return result


def self_test():
    # Reproduce original failure: all tied scores select all pixels.
    x=np.zeros((10,10)); k=25
    old=x>=np.partition(x.ravel(),-k)[-k]
    assert old.sum()==100
    order=np.random.default_rng(42).permutation(x.size).reshape(x.shape)
    assert exact_topk(x,k,order).sum()==25
    assert np.array_equal(exact_topk(x,k,order),exact_topk(x,k,order))
    x.ravel()[:3]=2
    assert exact_topk(x,k,order).ravel()[:3].all()
    assert exact_topk(x,0,order).sum()==0 and exact_topk(x,100,order).sum()==100
    assert np.isfinite(bce(np.array([True,False]),np.array([0,1]),np.array([-1000,1000]))).all()
    assert np.isfinite(bce(np.array([True,False]),np.array([0,1]))).all()
    # 500-pixel component: one corrected pixel is 0.2%, not full recovery.
    err=np.ones((20,25),bool); h=np.zeros_like(err); h[0,0]=True; v=np.zeros_like(err)
    a={}; structural_counts(err,h,v,a,'FN'); row=finalize_structure(a)['FN/201-inf']
    assert row['components']==1 and row['any_recovery']==1
    assert row['pixel_weighted_recovery']==.002 and row['component_recovery_rates']['100']==0
    # Overlapping corrections counted once.
    v[0,0]=True; v[0,1]=True; a={}; structural_counts(err,h,v,a,'FN')
    assert a['FN/201-inf']['recovered_union']==2
    # Empty and complete recovery.
    a={}; structural_counts(np.zeros_like(err),h,v,a,'FN'); assert a=={}
    structural_counts(err,err,err,a,'FN'); assert finalize_structure(a)['FN/201-inf']['pixel_weighted_recovery']==1
    # Run actual image path against a synthetic HDF5 group, checking exact budgets.
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'fixture.h5'
        with h5py.File(path,'w') as f:
            f.attrs['checkpoint_type']='val'; f.attrs['network']='synthetic'
            g=f.create_group('s1/validation/image_1'); gt=np.zeros((10,10)); gt[2:8,2:8]=1
            g['gt_mask']=gt
            for v in 'IHV':
                z=np.where(gt>0,4.,-4.); z[3:5,3:5]= -4 if v=='I' else 4
                g[f'logit_{v}']=z; g[f'prob_{v}']=expit(z)
        r=run(path)['seeds']['s1']['validation']; assert r['n_images']==1 and r['images_with_all_logits']==1
        vals=[v for k,v in r['selection'].items() if k.startswith('all_views_descriptive/0.25/')]
        assert vals and all(v['selected_pixels']==25 for v in vals)
        assert r['structure']['FN/1-10']['pixel_weighted_recovery']==1
        with h5py.File(path,'a') as f: f.create_group('s1/test')
        try: run(path)
        except ValueError as e: assert 'non-development split' in str(e)
        else: raise AssertionError('test split not blocked')
    print('PASS: tied-score budget, deterministic selection, score priority, extreme BCE, area recovery, union, empty/full recovery, HDF5 integration, test-split rejection')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--predictions',nargs='+',type=Path)
    parser.add_argument('--output',type=Path,default=Path('final_diagnostics_cpu.json'))
    args=parser.parse_args()
    if args.self_test: self_test()
    if args.predictions:
        results=[run(p) for p in args.predictions]
        args.output.write_text(json.dumps({'budgets':BUDGETS,'thresholds':THRESHOLDS,'results':results},indent=2,allow_nan=False))
        print('Saved',args.output)
    elif not args.self_test: parser.error('use --self-test or --predictions')

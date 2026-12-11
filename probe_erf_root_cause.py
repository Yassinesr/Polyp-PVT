"""Frozen-checkpoint root-cause audit. No training, no benchmark access.

The attention intervention is a causal dependency check, not a performance
ablation. Other measurements are descriptive. Training sample diagnostics use
eval mode and fixed 352 inputs, not historical train-mode selections.
"""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms

from eloc_results import pairs, digest
from hosts import get_host, clone_commit
from utils.dataloader import test_dataset
from probe_flip_robustness import norm, dice, VIEWS
from lib.erf_training import choose_masks

PIN = 'ca08522ae77cbda6c5056609e7951b502dbb08f2'
NAMES = ('p2','p3','p4','p5')
SEED = 'erf-root-cause-v1'
TRAIN_N = 128


def scores(z, shape):
    p=F.interpolate(z.float(),size=shape,mode='bilinear',align_corners=False).sigmoid()[0,0].cpu().numpy()
    if not np.isfinite(p).all():
        raise ValueError('Nonfinite prediction')
    return p


def soft_dice(p,y):
    return float((2*(p*y).sum()+1)/(p.sum()+y.sum()+1))


def shift(t):
    h,w=t.shape[-2:]
    yy=torch.linspace(-1,1,h,device=t.device,dtype=t.dtype)[:,None]
    xx=torch.linspace(-1,1,w,device=t.device,dtype=t.dtype)[None,:]
    return 5*(yy+xx)+3


@torch.inference_mode()
def attention_intervention(model,x):
    """Change previous FG/BG outputs before they feed the next attention stage."""
    if model.num_class!=1 or not model.use_softmax:
        raise ValueError('Expected actual single-channel softmax host')
    base=tuple(z.clone() for z in model(x))
    results={}
    stages=[('p5_to_p4','agg1',None,3,2),
            ('p4_to_p3','ra4_conv5_fg','ra4_conv5_bg',2,1),
            ('p3_to_p2','ra3_conv4_fg','ra3_conv4_bg',1,0)]
    for key,fg,bg,src,dst in stages:
        handles=[]
        if bg is None:
            def both(_,__,out):
                return out[0]+shift(out[0]),out[1]-shift(out[1])
            handles.append(model.get_submodule(fg).register_forward_hook(both))
        else:
            handles.append(model.get_submodule(fg).register_forward_hook(lambda _,__,t:t+shift(t)))
            handles.append(model.get_submodule(bg).register_forward_hook(lambda _,__,t:t-shift(t)))
        try:
            after=model(x)
        finally:
            for h in handles:
                h.remove()
        direct=float((after[src]-base[src]).abs().max())
        direct_bg=float((after[src+4]-base[src+4]).abs().max())
        downstream=float((after[dst]-base[dst]).abs().max())
        results[key]=dict(source_fg_change=direct,source_bg_change=direct_bg,
                          downstream_change=downstream,
                          dependency_absent=direct>1e-3 and direct_bg>1e-3 and downstream<=1e-6)
    return results


def confusion(mask,y):
    return dict(dice=dice(mask,y),fn=int((~mask&y).sum()),fp=int((mask&~y).sum()))


def geometry(y,mask):
    # Fixed bands in 352-input pixel units. Far background and interior errors
    # are different from near-boundary errors; not proof of semantic causes.
    inside=cv2.distanceTransform(y.astype(np.uint8),cv2.DIST_L2,5)
    outside=cv2.distanceTransform((~y).astype(np.uint8),cv2.DIST_L2,5)
    fn=y&~mask; fp=~y&mask
    out={}
    for name,err,dist in [('fn',fn,inside),('fp',fp,outside)]:
        out[name]={str(k):int((err&(dist<=k)).sum()) for k in (2,4,8,16)}
        out[name]['total']=int(err.sum())
    n,lab,stats,_=cv2.connectedComponentsWithStats(y.astype(np.uint8),connectivity=8)
    out['gt_components']=int(n-1)
    out['missed_components']=sum(not bool(mask[lab==i].any()) for i in range(1,n))
    return out


def selection_audit(logits,gt):
    y=gt>=.5
    raw=[z>=0 for z in logits]
    pp=[z.sigmoid() for z in logits]
    normalized=[(p-p.amin(dim=(-2,-1),keepdim=True))/
                (p.amax(dim=(-2,-1),keepdim=True)-p.amin(dim=(-2,-1),keepdim=True)).clamp_min(1e-8)>=.5
                for p in pp]
    wrong_raw=[v!=y for v in raw]
    wrong_norm=[v!=y for v in normalized]
    shared_raw=torch.stack(wrong_raw).all(0)
    shared_norm=torch.stack(wrong_norm).all(0)
    all_correct=torch.stack([~v for v in wrong_raw]).all(0)
    result={}
    for mode in ('hard','persistent'):
        masks=choose_masks(logits,gt,mode)
        for c,cls in enumerate(('background','foreground')):
            count=dict(selected=0,wrong_raw=0,wrong_norm=0,shared_raw=0,shared_norm=0,
                       all_correct_raw=0,soft_edge=0,available_shared_raw=0,available_shared_norm=0)
            valid=(y if c else ~y)
            for i,parts in enumerate(masks):
                m=parts[c]
                count['selected']+=int(m.sum())
                count['wrong_raw']+=int((m&wrong_raw[i]).sum())
                count['wrong_norm']+=int((m&wrong_norm[i]).sum())
                count['shared_raw']+=int((m&shared_raw).sum())
                count['shared_norm']+=int((m&shared_norm).sum())
                count['all_correct_raw']+=int((m&all_correct).sum())
                count['soft_edge']+=int((m&(gt>0)&(gt<1)).sum())
                count['available_shared_raw']+=int((valid&shared_raw).sum())
                count['available_shared_norm']+=int((valid&shared_norm).sum())
            result[mode+'_'+cls]=count
    return result


@torch.inference_mode()
def analyze(model,host,x,gt_image):
    g=np.asarray(gt_image)
    y=g>128
    if not y.any():
        raise ValueError('Empty lesion mask')
    native_soft=g.astype(np.float32)
    native_soft/=native_soft.max()+1e-8
    gt=transforms.Compose([transforms.Resize((352,352)),transforms.ToTensor()])(gt_image)[None].cuda()
    y352=(gt[0,0]>=.5).cpu().numpy()
    hs=[]
    logits=[]
    for dims in VIEWS:
        heads=host.heads(model(x.flip(dims) if dims else x))
        heads=tuple(z.flip(dims) if dims else z for z in heads)
        hs.append(heads)
        logits.append(host.logit(heads).float())
    pp=np.stack([scores(z,y.shape) for z in logits])
    raw=pp>=.5
    normed=np.stack([norm(p)>=.5 for p in pp])
    raw_shared=(raw!=y[None]).all(0)
    norm_shared=(normed!=y[None]).all(0)
    row=dict(gt=int(y.sum()),bg=int((~y).sum()),
             raw=confusion(raw[0],y),normalized=confusion(normed[0],y),
             raw_soft_dice=soft_dice(pp[0],native_soft),
             norm_soft_dice=soft_dice(norm(pp[0]),native_soft),
             raw_norm_disagree=int((raw[0]!=normed[0]).sum()),
             norm_corrected=int(((normed[0]==y)&(raw[0]!=y)).sum()),
             norm_damaged=int(((normed[0]!=y)&(raw[0]==y)).sum()),
             raw_shared_fn=int((raw_shared&y).sum()),norm_shared_fn=int((norm_shared&y).sum()),
             raw_shared_fp=int((raw_shared&~y).sum()),norm_shared_fp=int((norm_shared&~y).sum()),
             shared_overlap=int((raw_shared&norm_shared).sum()),
             shared_union=int((raw_shared|norm_shared).sum()),
             effective_raw_threshold=float((pp[0].max()+pp[0].min())/2),
             saturated_fraction=float(((pp[0]<.001)|(pp[0]>.999)).mean()))
    head=hs[0]
    total=logits[0]
    all_masks=[normed[0]]
    head_scores={}
    for i,k in enumerate(NAMES):
        hm=norm(scores(head[i],y.shape))>=.5
        all_masks.append(hm)
        head_scores[k]=confusion(hm,y)
        head_scores['without_'+k]=confusion(norm(scores(total-head[i],y.shape))>=.5,y)
    # Counterfactual FG/BG usage is diagnostic only; no rule selected.
    fg_bg=norm(scores(total-sum(head[4:]),y.shape))>=.5
    head_scores['fg_minus_bg']=confusion(fg_bg,y)
    oracle=(np.stack(all_masks)==y[None]).any(0)
    head_scores['head_oracle']=confusion(np.where(oracle,y,~y),y)
    row['heads']=head_scores
    row['head_recoverable_fn']=int((y&~normed[0]&oracle).sum())
    row['head_recoverable_fp']=int((~y&normed[0]&oracle).sum())
    row['geometry']=geometry(y352,norm(scores(total,(352,352)))>=.5)
    row['selection']=selection_audit(logits,gt)
    # Grid projection is a proxy, not a mathematical upper bound.
    row['grid_proxy']={}
    yy=torch.from_numpy(y352.astype(np.float32))[None,None]
    for stride in (4,8,16,32):
        low=F.avg_pool2d(yy,stride,stride)
        up=F.interpolate(low,size=(352,352),mode='bilinear',align_corners=False)[0,0].numpy()
        row['grid_proxy'][str(stride)]=dice(up>=.5,y352)
    return row


def ratio(a,b):
    return a/b if b else None


def aggregate(rows):
    out={}
    for k in ('raw','normalized'):
        out[k]={q:float(np.mean([r[k][q] if q=='dice' else r[k][q]/max(1,r['gt' if q=='fn' else 'bg'])
                                 for r in rows])) for q in ('dice','fn','fp')}
    for k in ('raw_soft_dice','norm_soft_dice','effective_raw_threshold','saturated_fraction'):
        out[k]=float(np.mean([r[k] for r in rows]))
    for prefix in ('raw','norm'):
        for typ in ('fn','fp'):
            k=prefix+'_shared_'+typ
            out[k]=float(np.mean([r[k]/max(1,r['gt' if typ=='fn' else 'bg']) for r in rows]))
    out['shared_jaccard']=ratio(sum(r['shared_overlap'] for r in rows),sum(r['shared_union'] for r in rows))
    for k in ('raw_norm_disagree','norm_corrected','norm_damaged','head_recoverable_fn','head_recoverable_fp'):
        out[k]=sum(r[k] for r in rows)
    out['head_dice']={k:float(np.mean([r['heads'][k]['dice'] for r in rows])) for k in rows[0]['heads']}
    out['grid_proxy']={k:float(np.mean([r['grid_proxy'][k] for r in rows])) for k in rows[0]['grid_proxy']}
    out['geometry']={}
    for typ in ('fn','fp'):
        counts={k:sum(r['geometry'][typ][k] for r in rows) for k in rows[0]['geometry'][typ]}
        out['geometry'][typ]=dict(counts=counts,fraction_within={k:ratio(v,counts['total']) for k,v in counts.items() if k!='total'})
    out['geometry']['missed_components']=sum(r['geometry']['missed_components'] for r in rows)
    out['geometry']['gt_components']=sum(r['geometry']['gt_components'] for r in rows)
    out['selection']={}
    for key in rows[0]['selection']:
        counts={k:sum(r['selection'][key][k] for r in rows) for k in rows[0]['selection'][key]}
        out['selection'][key]=dict(counts=counts,fraction={k:ratio(v,counts['selected']) for k,v in counts.items()
             if k not in ('selected','available_shared_raw','available_shared_norm')},
             shared_raw_recall=ratio(counts['shared_raw'],counts['available_shared_raw']),
             shared_norm_recall=ratio(counts['shared_norm'],counts['available_shared_norm']))
    return out


def self_test():
    z=torch.randn(2,1,4,5,requires_grad=True)
    a=z.softmax(1)
    assert torch.equal(a,torch.ones_like(a))
    assert torch.count_nonzero(torch.autograd.grad(a.sum(),z)[0])==0
    g=np.zeros((20,20),bool);g[5:15,5:15]=1
    geo=geometry(g,np.zeros_like(g))
    assert geo['fn']['total']==100 and geo['missed_components']==1
    assert geo['fn']['2']<geo['fn']['4']<geo['fn']['8']
    print('Single-channel attention and geometry self-tests PASS')


@torch.inference_mode()
def run(a):
    self_test()
    torch.set_num_threads(2)
    run=Path(a.run)
    out=Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    if not (run/'COMPLETE').is_file():
        raise ValueError('Incomplete run')
    ck=run/'checkpoints/PolypPVT.pth'
    sha=digest(ck)
    if sha!=(run/'checkpoint.sha256').read_text().split()[0]:
        raise ValueError('Checkpoint digest mismatch')
    recipe=(run/'recipe.txt').read_text().splitlines()
    if clone_commit(a.host_root)!=PIN or recipe[1]!=PIN:
        raise ValueError('Host commit mismatch')
    if digest(Path(a.host_root)/'models/res2net50_v1b_26w_4s-3cf99910.pth')!=recipe[2].split()[0]:
        raise ValueError('Pretrained weight hash mismatch')
    manifest=json.loads((run/'manifest.json').read_text())
    host=get_host('pranetv2',a.host_root)
    host.preflight()
    model=host.build()
    model.load_state_dict(torch.load(ck,map_location='cpu'))
    model.cuda().eval()
    result={}
    interventions=[]
    for key,root in [('train',Path('dataset/TrainDataset')),('validation',Path('dataset/ValidationDataset'))]:
        actual=pairs(root)
        if [list(r) for r in actual]!=manifest[key]:
            raise ValueError('Manifest mismatch '+key)
        masks=root/'masks' if (root/'masks').is_dir() else root/'gt'
        loader=test_dataset(str(root/'images')+'/',str(masks)+'/',352)
        if loader.size!=len(actual):
            raise ValueError('Loader count mismatch')
        eligible=set(range(loader.size))
        if key=='train':
            eligible=set(sorted(eligible,key=lambda i:hashlib.sha256((SEED+actual[i][0]).encode()).hexdigest())[:TRAIN_N])
        rows=[]
        for i in sorted(eligible):
            loader.index=i
            x,gt,name=loader.load_data()
            x=x.cuda()
            if key=='train' and len(interventions)<4:
                interventions.append(dict(image=name,**attention_intervention(model,x)))
            row=analyze(model,host,x,gt)
            rows.append(dict(image=name,**row))
            if len(rows)%20==0:
                print(key,len(rows),'/',len(eligible),flush=True)
        result[key]=dict(n=len(rows),summary=aggregate(rows),per_image=rows)
    payload=dict(checkpoint_sha256=sha,host_commit=PIN,code_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                 attention_interventions=interventions,
                 scope='Frozen eval-mode train sample and reused validation; not independent or historical training selections',
                 results=result)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(attention_interventions=interventions,
                          results={k:v['summary'] for k,v in result.items()}),indent=2,allow_nan=False))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run')
    p.add_argument('--out')
    p.add_argument('--host-root',default='../PraNet-V2/binary_seg')
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if a.self_test:
        self_test()
    elif a.run and a.out:
        run(a)
    else:
        p.error('--run and --out required')

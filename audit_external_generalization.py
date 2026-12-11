"""Retrospective cross-dataset audit; no training, selection, or dataset edits.

Official upright saved-map mDice/mIoU (existing MATLAB-style evaluator).
Additional float-map I/H/V diagnostics, never used to change the official metric.
All arms and datasets fixed before inspection.
"""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess

import numpy as np

from eloc_results import pairs,digest,SETS
from lib.binary_attention import PIN,recorded_mode,install,dependency_check

ARMS={
 'A6':('runs/eloc_validated_s1/A6','runs/erf_training_s1/A6.json','8ed874497228','legacy'),
 'hard':('runs/erf_training_s1/hard','runs/erf_training_s1/hard/probe.json','14d93d3b2386','legacy'),
 'persistent':('runs/erf_training_s1/persistent','runs/erf_training_s1/persistent/probe.json','79afc26d7f0f','legacy'),
 'global':('runs/binary_attention_s1/global','runs/binary_attention_s1/global/probe.json','717f0adfdd0a','global'),
 'spatial':('runs/binary_attention_s1/spatial','runs/binary_attention_s1/spatial/probe.json','6b96b9773b20','spatial'),
}
EXPECTED=dict(zip(SETS,(60,62,100,380,196)))
UNSEEN=('CVC-300','CVC-ColonDB','ETIS-LaribPolypDB')
SAME=('CVC-ClinicDB','Kvasir')
VAL='ValidationDataset'


def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


def manifest(test):
    d={VAL:pairs('dataset/ValidationDataset')}
    d.update({s:pairs(test/s) for s in SETS})
    original=json.loads(Path(ARMS['A6'][0],'manifest.json').read_text())
    train=pairs('dataset/TrainDataset')
    if len(train)!=1288 or len(d[VAL])!=162:
        raise ValueError('Wrong locked train/val counts')
    if [list(x) for x in train]!=original['train'] or [list(x) for x in d[VAL]]!=original['validation']:
        raise ValueError('Locked source manifest mismatch')
    for s,n in EXPECTED.items():
        if len(d[s])!=n or [list(x) for x in d[s]]!=original[s]:
            raise ValueError('Locked benchmark manifest mismatch '+s)
    return d,original


def verify(arm,original,host_root):
    from hosts import get_host,clone_commit
    run,probe,prefix,expected_mode=ARMS[arm]
    run=Path(run);ck=run/'checkpoints/PolypPVT.pth'
    if not (run/'COMPLETE').is_file():
        raise ValueError('Incomplete training run '+arm)
    sha=digest(ck)
    if not sha.startswith(prefix) or sha!=(run/'checkpoint.sha256').read_text().split()[0]:
        raise ValueError('Checkpoint hash mismatch '+arm)
    m=json.loads((run/'manifest.json').read_text())
    for k in ('train','validation'):
        if m[k]!=original[k]:
            raise ValueError('Different source manifest '+arm)
    log=(run/'train.log').read_text()
    if 'CHECKPOINT SELECTION: validation Dice only' not in log or 'training finished: 29 epochs, best validation Dice' not in log:
        raise ValueError('Missing validation-only completion evidence '+arm)
    cmd=shlex.split((run/'command.txt').read_text())
    def arg(k,default=None):
        return cmd[cmd.index(k)+1] if k in cmd else default
    if arg('--eloc_arm')!='A6' or arg('--seed')!='1' or not arg('--val_path'):
        raise ValueError('Unexpected training recipe '+arm)
    if arg('--erf_mode')!=(arm if arm in ('hard','persistent') else None):
        raise ValueError('Unexpected mining mode '+arm)
    mode=recorded_mode(run)
    if mode!=expected_mode:
        raise ValueError('Unexpected attention mode '+arm)
    if mode!='legacy' and (ck.parent/'attention_mode.txt').read_text().strip()!=mode:
        raise ValueError('Missing attention checkpoint metadata')
    host=get_host('pranetv2',host_root);host.preflight()
    recipe=(run/'recipe.txt').read_text().splitlines()
    if clone_commit(host_root)!=PIN or recipe[1]!=PIN or digest(Path(host.weights))!=recipe[2].split()[0]:
        raise ValueError('Host/weight provenance mismatch')
    p=json.loads(Path(probe).read_text())
    if p['checkpoint_sha256']!=sha or p.get('attention_mode','legacy')!=mode:
        raise ValueError('Probe provenance mismatch '+arm)
    clean=p['summary']['all']['clean']
    if clean['n']!=162:
        raise ValueError('Prior validation coverage mismatch')
    return host,ck,sha,mode,clean


def prepare(a):
    root=Path(a.root)
    if root.exists():
        raise FileExistsError(root)
    d,original=manifest(Path(a.test))
    for arm in ARMS:
        verify(arm,original,a.host_root)
    root.mkdir(parents=True)
    write(root/'manifest.json',d)
    write(root/'protocol.json',dict(arms=list(ARMS),test=str(Path(a.test).resolve()),
          host_root=str(Path(a.host_root).resolve()),code=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
          evaluator_sha256=digest(Path('eval_dice.py')),
          scope='Retrospective, previously inspected benchmarks, no training or selection.'))
    print('Prepared locked audit:',root,flush=True)


def evaluate(a):
    import cv2
    import torch
    import torch.nn.functional as F
    import eval_dice as ev
    from utils.dataloader import test_dataset
    from probe_flip_robustness import VIEWS,measure
    root=Path(a.root);out=root/a.arm
    protocol=json.loads((root/'protocol.json').read_text())
    if str(Path(a.test).resolve())!=protocol['test'] or str(Path(a.host_root).resolve())!=protocol['host_root']:
        raise ValueError('Audit path changed')
    if digest(Path('eval_dice.py'))!=protocol['evaluator_sha256']:
        raise ValueError('Evaluator changed')
    if subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()!=protocol['code']:
        raise ValueError('Audit code revision changed')
    d,original=manifest(Path(a.test))
    if json.loads(json.dumps(d))!=json.loads((root/'manifest.json').read_text()):
        raise ValueError('Audit manifest changed')
    host,ck,sha,mode,prior=verify(a.arm,original,a.host_root)
    out.mkdir(exist_ok=False)
    model=host.build()
    install(model,mode)
    model.load_state_dict(torch.load(ck,map_location='cpu'),strict=True)
    model.cuda().eval().requires_grad_(False)
    ev.set_thresholds('matlab')
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    result={};dependencies=[]
    with torch.inference_mode():
        for name in [VAL]+SETS:
            data=Path('dataset/ValidationDataset') if name==VAL else Path(a.test)/name
            mask_dir=data/('masks' if (data/'masks').is_dir() else 'gt')
            loader=test_dataset(str(data/'images')+'/',str(mask_dir)+'/',352)
            expected=d[name]
            if loader.size!=len(expected):
                raise ValueError('Wrong loader coverage '+name)
            maps=out/'maps'/name;maps.mkdir(parents=True)
            rows=[]
            for i,(im,gt_name,*_) in enumerate(expected):
                x,g,fname=loader.load_data()
                if Path(fname).stem!=Path(im).stem:
                    raise ValueError('Loader order mismatch '+im)
                x=x.cuda()
                # Validate mode restoration before benchmark access.
                if name==VAL and i<4 and mode!='legacy':
                    dependencies.append(dict(image=fname,**dependency_check(model,x)))
                gt=ev.read_gt(str(mask_dir/gt_name))
                if not gt.any():
                    raise ValueError('Empty mask '+im)
                pp=[]
                for dims in VIEWS:
                    z=host.logit(host.heads(model(x.flip(dims) if dims else x)))
                    if dims:
                        z=z.flip(dims)
                    pp.append(F.interpolate(z,size=gt.shape,mode='bilinear',align_corners=False).sigmoid()[0,0].cpu().numpy())
                pp=np.stack(pp)
                if not np.isfinite(pp).all():
                    raise ValueError('Nonfinite prediction '+im)
                # Exactly the Test_maps.py minmax and cv2 saved-map path.
                p=pp[0]
                p=(p-p.min())/(p.max()-p.min()+1e-8)
                path=maps/(Path(im).stem+'.png')
                if not cv2.imwrite(str(path),p*255):
                    raise IOError('Could not save '+str(path))
                saved,resized=ev.read_map(str(path),gt.shape)
                if resized or saved.dtype!=np.uint8:
                    raise ValueError('Unexpected saved map '+str(path))
                s=ev.image_scores(saved,gt)
                diag=measure(pp,gt)
                target=np.asarray(g,np.float32)
                target=target/(target.max()+1e-8)
                soft=float(format((2*(p*target).sum()+1)/(p.sum()+target.sum()+1),'.4f'))
                rows.append(dict(image=im,area=float(gt.mean()),soft_dice=soft,mDice=s['meandic'],mIoU=s['meaniou'],saved_dice05=s['dice05'],**diag))
                if (i+1)%50==0:
                    print(a.arm,name,i+1,'/',loader.size,flush=True)
            keys=('soft_dice','mDice','mIoU','saved_dice05','upright','worst_view','mean_fusion','pixel_oracle','fn_rate','fp_rate','shared_fn','shared_fp')
            result[name]={k:float(np.mean([r[k] for r in rows])) for k in keys}
            result[name]['n']=len(rows)
            write(out/(name+'.json'),rows)
            if name==VAL:
                for k in ('upright','worst_view','mean_fusion','shared_fn','shared_fp'):
                    if abs(result[name][k]-prior[k])>.0002:
                        raise ValueError('Validation reproduction mismatch '+k)
                if mode!='legacy' and any(max(r[k] for r in dependencies)<=1e-6 for k in ('p5_to_p4','p4_to_p3','p3_to_p2')):
                    raise ValueError('Restored attention lacks dependency')
                print('PASS: validation reproduction and attention provenance',flush=True)
            print(a.arm,name,result[name],flush=True)
    # Ensure all maps are accounted for, and cross-check official evaluator.
    for name in SETS:
        both,missing,extra=ev.list_images(a.test,str(out), 'maps',name)
        if missing or extra or len(both)!=EXPECTED[name]:
            raise ValueError('Map coverage mismatch '+name)
    official=ev.score_run(a.test,str(out),'maps',SETS)
    for s,(di,io,n) in official.items():
        if n!=result[s]['n'] or abs(di-result[s]['mDice'])>1e-10 or abs(io-result[s]['mIoU'])>1e-10:
            raise ValueError('Official score discrepancy '+s)
    if set(official)!=set(SETS):
        raise ValueError('Missing official scores')
    write(out/'result.json',dict(arm=a.arm,checkpoint_sha256=sha,attention_mode=mode,
         manifest_sha256=digest(root/'manifest.json'),protocol_sha256=digest(root/'protocol.json'),
         attention_dependency=dependencies,sets=result))
    (out/'COMPLETE').write_text('complete\n')
    print('COMPLETE',a.arm,flush=True)


def ranks(x):
    a=np.asarray(x);r=np.empty(len(a),float)
    for v in np.unique(a):
        ix=a==v
        r[ix]=((a<v).sum()+1+(a<=v).sum())/2
    return r


def summarize(a):
    root=Path(a.root);d={}
    for arm,(_,_,prefix,mode) in ARMS.items():
        p=root/arm
        if not (p/'COMPLETE').is_file():
            raise ValueError('Missing completed arm '+arm)
        r=json.loads((p/'result.json').read_text())
        if r['arm']!=arm or not r['checkpoint_sha256'].startswith(prefix) or r['attention_mode']!=mode or r['manifest_sha256']!=digest(root/'manifest.json') or r['protocol_sha256']!=digest(root/'protocol.json'):
            raise ValueError('Result provenance mismatch '+arm)
        if set(r['sets'])!={VAL,*SETS} or any(r['sets'][s]['n']!=n for s,n in {VAL:162,**EXPECTED}.items()):
            raise ValueError('Incomplete results '+arm)
        d[arm]=r['sets']
    def avg(row,ss,k):return float(np.mean([row[s][k] for s in ss]))
    table={}
    for arm,row in d.items():
        table[arm]={k:dict(validation=row[VAL][k],**{s:row[s][k] for s in SETS},
                   five_mean=avg(row,SETS,k),unseen_mean=avg(row,UNSEEN,k),
                   same_source_mean=avg(row,SAME,k)) for k in ('soft_dice','mDice','mIoU','upright','shared_fn','fn_rate','fp_rate','worst_view','mean_fusion')}
    for metric in ('soft_dice','mDice','mIoU','upright','shared_fn','fn_rate','fp_rate'):
        print('\n'+metric+' (%)')
        keys=list(table['A6'][metric])
        print(f"{'arm':12s}"+''.join(f'{k:>18s}' for k in keys))
        for arm in ARMS:
            print(f'{arm:12s}'+''.join(f'{100*table[arm][metric][k]:18.3f}' for k in keys))
    print('\nDelta vs A6 (official mDice pp)')
    for arm in ARMS:
        print(arm,{k:round(100*(v-table['A6']['mDice'][k]),4) for k,v in table[arm]['mDice'].items()})
    correlations={}
    for val_metric in ('soft_dice','mDice','upright'):
        v=[table[arm][val_metric]['validation'] for arm in ARMS]
        for target in ('five_mean','unseen_mean','same_source_mean'):
            y=[table[arm]['mDice'][target] for arm in ARMS]
            rv,ry=ranks(v),ranks(y)
            c=float(np.corrcoef(rv,ry)[0,1]) if np.std(rv)>0 and np.std(ry)>0 else None
            correlations[val_metric+' -> '+target]=c
    print('\nDescriptive Spearman correlations (5 related single-seed checkpoints):',correlations)
    print('No significance test, model selection, or independent generalization claim.')
    write(root/'summary.json',dict(table=table,correlations=correlations,scope='Exploratory; no ranking-based checkpoint or method selection.'))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('prepare','evaluate','summarize'))
    p.add_argument('--root',default='runs/external_generalization_s1')
    p.add_argument('--test',default=os.environ.get('ELOC_TEST','dataset/TestDataset'))
    p.add_argument('--host-root',default=os.environ.get('PRANETV2_ROOT','../PraNet-V2/binary_seg'))
    p.add_argument('--arm',choices=ARMS)
    a=p.parse_args()
    if a.action=='prepare':
        prepare(a)
    elif a.action=='evaluate':
        if not a.arm:
            p.error('--arm required')
        evaluate(a)
    else:
        summarize(a)

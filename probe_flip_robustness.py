"""Frozen-checkpoint diagnostic only. Reads ValidationDataset, never benchmark images.
All perturbation severities fixed before running; no target-domain tuning.
Diagnostic metrics are not the benchmark threshold-sweep mDice.
"""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from hosts import get_host
from utils.dataloader import test_dataset
from eloc_results import pairs

CONDITIONS = ('clean', 'gamma_080', 'gamma_125', 'color_gain', 'lowfreq_light',
              'detail_075', 'detail_050', 'native_512')
VIEWS = ((), (-1,), (-2,))


def perturb(x, condition):
    """x is [1,3,H,W] RGB in [0,1]. No geometric/mask alteration."""
    if condition in ('clean', 'native_512'):
        return x
    if condition.startswith('gamma_'):
        return x.pow(.8 if condition == 'gamma_080' else 1.25)
    if condition == 'color_gain':
        return (x * x.new_tensor([1.10, 1., .90])[None, :, None, None]).clamp(0, 1)
    if condition == 'lowfreq_light':
        h, w = x.shape[-2:]
        yy = torch.linspace(-1, 1, h, device=x.device)[:, None]
        xx = torch.linspace(-1, 1, w, device=x.device)[None, :]
        # Smooth, bounded spatial illumination gradient (0.85--1.15).
        field = 1 + .075 * (xx + yy)
        return (x * field).clamp(0, 1)
    if condition.startswith('detail_'):
        scale = .75 if condition == 'detail_075' else .5
        h, w = x.shape[-2:]
        z = F.interpolate(x, size=(round(h*scale), round(w*scale)), mode='area')
        return F.interpolate(z, size=(h, w), mode='bilinear', align_corners=False)
    raise ValueError(condition)


def dice(a, y):
    return float((2 * np.count_nonzero(a & y) + 1e-8) /
                 (np.count_nonzero(a) + np.count_nonzero(y) + 1e-8))


def norm(p):
    return (p - p.min()) / max(float(p.max() - p.min()), 1e-8)


def measure(probs, gt):
    # Each mask uses the repository's per-image min-max normalization.
    # Also report raw sigmoid thresholding to expose calibration dependence.
    raw = probs >= .5
    normalized = np.stack([norm(p) for p in probs])
    hard = normalized >= .5
    assert len(hard) == 3
    # Exact disjoint partition of errors in the upright prediction.
    fn = gt & ~hard[0]
    fp = ~gt & hard[0]
    shared_fn = gt & ~hard.any(axis=0)
    shared_fp = ~gt & hard.all(axis=0)
    repair_fn = fn & ~shared_fn
    repair_fp = fp & ~shared_fp
    assert np.count_nonzero(fn) == np.count_nonzero(shared_fn) + np.count_nonzero(repair_fn)
    assert np.count_nonzero(fp) == np.count_nonzero(shared_fp) + np.count_nonzero(repair_fp)
    correct = (hard == gt[None]).any(axis=0)
    oracle = np.where(correct, gt, ~gt)
    ds = [dice(v, gt) for v in hard]
    pixels = gt.size
    fg = max(1, np.count_nonzero(gt))
    bg = max(1, np.count_nonzero(~gt))
    return dict(upright=ds[0], mean_view=float(np.mean(ds)), worst_view=min(ds),
                best_view=max(ds), mean_fusion=dice(normalized.mean(axis=0) >= .5, gt),
                pixel_oracle=dice(oracle, gt), raw_upright=dice(raw[0], gt),
                disagreement=float(np.mean(hard.any(axis=0) != hard.all(axis=0))),
                fn_rate=float(fn.sum()/fg), fp_rate=float(fp.sum()/bg),
                shared_fn=float(shared_fn.sum()/fg), recoverable_fn=float(repair_fn.sum()/fg),
                shared_fp=float(shared_fp.sum()/bg), recoverable_fp=float(repair_fp.sum()/bg),
                shared_error_pixels=int(shared_fn.sum()+shared_fp.sum()),
                recoverable_error_pixels=int(repair_fn.sum()+repair_fp.sum()), pixels=pixels)


def self_test():
    y = np.array([[True, True], [False, False]])
    p = np.array([[[.9,.1],[.9,.1]], [[.9,.9],[.9,.1]], [[.9,.1],[.1,.1]]])
    m = measure(p, y)
    assert m['shared_error_pixels'] == 0 and m['recoverable_error_pixels'] == 2
    assert m['pixel_oracle'] == 1.
    same = measure(np.repeat(p[:1], 3, axis=0), y)
    assert same['shared_error_pixels'] == 2 and same['recoverable_error_pixels'] == 0
    assert abs(same['pixel_oracle'] - same['upright']) < 1e-10
    x = torch.linspace(0, 1, 3*32*32).reshape(1,3,32,32)
    for cond in CONDITIONS:
        z = perturb(x, cond)
        assert z.shape == x.shape and torch.isfinite(z).all() and 0 <= z.min() <= z.max() <= 1
    assert torch.equal(perturb(x, 'clean'), x)


def summary(rows):
    result = {}
    keys = ['upright', 'mean_view', 'worst_view', 'best_view', 'mean_fusion',
            'pixel_oracle', 'raw_upright', 'disagreement', 'fn_rate', 'fp_rate',
            'shared_fn', 'recoverable_fn', 'shared_fp', 'recoverable_fp']
    # Size and contrast thresholds fixed before running, not chosen by results.
    groups = {'all': lambda r: True, 'small_le_2pct': lambda r:r['area']<=.02,
              'larger_gt_2pct': lambda r:r['area']>.02,
              'low_contrast_le_005': lambda r:r['contrast'] is not None and r['contrast']<=.05,
              'higher_contrast_gt_005': lambda r:r['contrast'] is not None and r['contrast']>.05}
    for group, select in groups.items():
        result[group] = {}
        clean = {r['image']:r for r in rows if r['condition']=='clean' and select(r)}
        for cond in CONDITIONS:
            rr = [r for r in rows if r['condition']==cond and r['image'] in clean]
            if not rr:
                continue
            agg = {k:float(np.mean([r[k] for r in rr])) for k in keys}
            agg['n'] = len(rr)
            agg['upright_delta_vs_clean'] = float(np.mean([r['upright']-clean[r['image']]['upright'] for r in rr]))
            agg['oracle_gain'] = agg['pixel_oracle'] - agg['upright']
            total = sum(r['shared_error_pixels']+r['recoverable_error_pixels'] for r in rr)
            agg['shared_fraction_of_upright_errors'] = (sum(r['shared_error_pixels'] for r in rr)/total if total else None)
            result[group][cond] = agg
    return result


@torch.inference_mode()
def run(a):
    self_test()
    run_dir = Path(a.run)
    if not (run_dir/'COMPLETE').is_file():
        raise SystemExit('Expected a completed screening run')
    ck = run_dir/'checkpoints/PolypPVT.pth'
    from eloc_results import digest
    stored = (run_dir/'checkpoint.sha256').read_text().split()[0]
    if digest(ck) != stored:
        raise SystemExit('Checkpoint digest mismatch')
    root = Path('dataset/ValidationDataset')
    manifest = json.loads((run_dir/'manifest.json').read_text())
    actual = pairs(root)
    if [list(r) for r in actual] != manifest['validation']:
        raise SystemExit('Validation manifest differs from recorded training run')
    masks = root/'masks'
    if not masks.is_dir():
        masks = root/'gt'
    loader = test_dataset(str(root/'images')+'/', str(masks)+'/', 352)
    if loader.size != len(actual):
        raise SystemExit('Validation loader coverage mismatch')
    host = get_host('pranetv2', a.host_root)
    host.preflight()
    model = host.build()
    from lib.binary_attention import recorded_mode, install, PIN
    from hosts import clone_commit
    mode = recorded_mode(run_dir)
    if mode != 'legacy':
        if clone_commit(a.host_root) != PIN:
            raise RuntimeError('Binary attention host mismatch')
        if (ck.parent/'attention_mode.txt').read_text().strip() != mode:
            raise RuntimeError('Checkpoint attention metadata mismatch')
        install(model,mode)
    model.load_state_dict(torch.load(ck, map_location='cpu'))
    model.cuda().eval()
    mu = torch.tensor([.485,.456,.406], device='cuda')[None,:,None,None]
    std = torch.tensor([.229,.224,.225], device='cuda')[None,:,None,None]
    rows = []
    dependency = []
    for i in range(loader.size):
        x, gt_image, name = loader.load_data()
        if mode != 'legacy' and i < 4:
            from lib.binary_attention import dependency_check
            dependency.append(dict(image=name, **dependency_check(model,x.cuda())))
        gt = np.asarray(gt_image) > 128
        if not gt.any():
            raise SystemExit('Empty validation mask: ' + name)
        rgb = (x.cuda()*std+mu).clamp(0,1)
        g = F.interpolate(torch.from_numpy(gt.copy()).float()[None,None].cuda(), size=rgb.shape[-2:], mode='nearest')[0,0].bool()
        gray = (rgb[0]*rgb.new_tensor([.299,.587,.114])[:,None,None]).sum(0)
        # Compare the lesion against a local outer ring, not all distant background.
        ring = F.max_pool2d(g[None,None].float(), 15, stride=1, padding=7)[0,0].bool() & ~g
        contrast = float((gray[g].mean()-gray[ring].mean()).abs()) if g.any() and ring.any() else None
        for cond in CONDITIONS:
            if cond == 'native_512':
                from torchvision import transforms
                native = transforms.Compose([transforms.Resize((512,512)), transforms.ToTensor()])(
                    loader.rgb_loader(loader.images[i]))[None].cuda()
                z = (native-mu)/std
            elif cond == 'clean':
                z = x.cuda()  # bit-identical to ordinary validation preprocessing
            else:
                z = (perturb(rgb, cond)-mu)/std
            pp = []
            for dims in VIEWS:
                v = z.flip(dims) if dims else z
                logit = host.logit(host.heads(model(v)))
                if dims:
                    logit = logit.flip(dims)
                p = F.interpolate(logit, size=gt.shape, mode='bilinear', align_corners=False).sigmoid()[0,0].cpu().numpy()
                if not np.isfinite(p).all():
                    raise RuntimeError('Nonfinite prediction: '+name)
                pp.append(p)
            rows.append(dict(image=name, condition=cond, area=float(gt.mean()), contrast=contrast,
                             **measure(np.stack(pp), gt)))
        if (i+1)%20==0:
            print(f'{i+1}/{loader.size}', flush=True)
    out = Path(a.out)
    if out.exists():
        raise SystemExit('Refusing to overwrite: '+str(out))
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(checkpoint=str(ck), checkpoint_sha256=stored, attention_mode=mode,
                   code_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                   metric='hard Dice at .5 after per-view minmax; raw sigmoid threshold also reported',
                   attention_dependency=dependency, summary=summary(rows), per_image=rows)
    out.write_text(json.dumps(payload, indent=2, allow_nan=False)+'\n')
    print(json.dumps(payload['summary']['all'], indent=2))


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run')
    p.add_argument('--out')
    p.add_argument('--host-root', default='../PraNet-V2/binary_seg')
    p.add_argument('--self-test', action='store_true')
    a=p.parse_args()
    if a.self_test:
        self_test()
        print('Probe self-test PASS')
    elif a.run and a.out:
        run(a)
    else:
        p.error('--run and --out required')

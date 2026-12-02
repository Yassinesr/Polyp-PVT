"""Gradient-similarity check for the cross-view sharpness step (no training).

The step under consideration (council 4, 2 Dec 2026): inside each training step, nudge the
weights uphill along the upright view's gradient, w' = w + rho * g_up / ||g_up||, and take the
flipped views' gradients at w'. Published work finds that a SAM ascent taken from the SAME batch
helps, while one taken from a DIFFERENT batch gives no gain or a loss (Andriushchenko and
Flammarion 2022; SAMPa 2024, appendix). The flipped views are the same images, flipped, so the
step lies somewhere between the two. This script measures where, on checkpoints that exist.

For each run it draws N pairs of training batches (X, Y), fixed by --seed, and computes the
gradient of the host's supervised loss (exactly as Train_noaug.py computes it for each view) for
  g_up = upright X,  g_h = X flipped left-right,  g_v = X flipped upside down,  g_o = upright Y.
  c_flip  = mean over pairs of (cos(g_up, g_h) + cos(g_up, g_v)) / 2
  c_other = mean over pairs of cos(g_up, g_o)                      (a different batch)
  r       = (c_flip - c_other) / (1 - c_other)
r is 0 where the flipped views' gradients are no more alike than another batch's (the regime in
which a cross-sample ascent has failed) and 1 where they are identical (same-batch SAM).

RULE, fixed before the first run:
  * Stages: "init" (the network as built: ImageNet backbone, seeded decoder) and "final" (each
    views-alone run's last.pth), six seeds, the screening network PraNet-V2 (views arm
    PRANETV2_S3), batch 8 at 352 x 352, 16 pairs, seed 0.
  * The sharpness step gets a training screen only if the median r over seeds is >= 0.5 at BOTH
    stages. Otherwise it is dropped without a training run, and that is reported.
  * The measurement does not train: BatchNorm runs on batch statistics as in training, but its
    running statistics are frozen (momentum 0); stochastic depth is off; fp32.

Usage (on the server, from the repo root):
  python grad_cos_check.py --host pranetv2 --host_root $PRANETV2_ROOT
  python grad_cos_check.py --selftest
"""
import argparse
import os
import random
import statistics as st
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
R_MIN = 0.5
VIEWS_ARM = {'polyppvt': 'S3', 'pranetv2': 'PRANETV2_S3'}
BATCH = {'polyppvt': 16, 'pranetv2': 8}
FLIP = {'h': lambda t: torch.flip(t, dims=[-1]), 'v': lambda t: torch.flip(t, dims=[-2])}


# ---------------------------------------------------------------- data
def load_pairs(img_root, gt_root, n_pairs, batch, size, seed):
    """n_pairs of (X, y_X, Y, y_Y) from distinct training images, chosen by `seed`."""
    files = sorted(f for f in os.listdir(img_root) if f.lower().endswith(('.jpg', '.png')))
    masks = set(os.listdir(gt_root))
    files = [f for f in files if os.path.splitext(f)[0] + '.png' in masks]
    need = 2 * n_pairs * batch
    if need > len(files):
        sys.exit('need {} images, found {} with masks in {}'.format(need, len(files), img_root))
    pick = random.Random(seed).sample(files, need)
    ti = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(),
                             transforms.Normalize(MEAN, STD)])
    tm = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor()])

    def load(names):
        xs, ys = [], []
        for f in names:
            with open(os.path.join(img_root, f), 'rb') as fh:
                xs.append(ti(Image.open(fh).convert('RGB')))
            with open(os.path.join(gt_root, os.path.splitext(f)[0] + '.png'), 'rb') as fh:
                ys.append(tm(Image.open(fh).convert('L')))
        return torch.stack(xs), torch.stack(ys)

    pairs = []
    for k in range(n_pairs):
        a = pick[2 * k * batch:(2 * k + 1) * batch]
        b = pick[(2 * k + 1) * batch:(2 * k + 2) * batch]
        pairs.append(load(a) + load(b))
    return pairs


# ---------------------------------------------------------------- measurement
def _params(model):
    return [p for p in model.parameters() if p.requires_grad]


def grad_vec(model, host, x, y, flip=None):
    """Gradient of one view's supervised loss, as Train_noaug.py computes it, flattened."""
    model.zero_grad(set_to_none=True)
    if flip is None:
        heads = host.heads(model(x))
    else:
        f = FLIP[flip]
        heads = [f(h) for h in host.heads(model(f(x)))]     # back to the upright frame
    host.sup_loss(heads, y).backward()
    g = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1).float()
                   for p in _params(model)])
    model.zero_grad(set_to_none=True)
    return g


def _cos(a, b):
    return float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-30))


def freeze_bn_stats(model):
    """BatchNorm keeps using batch statistics, but its running statistics stop moving."""
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.momentum = 0.0


def measure(model, host, pairs, device):
    """Per pair: cos(g_up, g_h), cos(g_up, g_v), cos(g_up, g_o)."""
    model.to(device).train()
    freeze_bn_stats(model)
    if hasattr(host, 'set_drop_path'):
        try:
            host.set_drop_path(model, 0.0)
        except Exception:
            pass
    rows = []
    for x, y, x2, y2 in pairs:
        x, y, x2, y2 = (t.to(device) for t in (x, y, x2, y2))
        g_up = grad_vec(model, host, x, y)
        c_h = _cos(g_up, grad_vec(model, host, x, y, 'h'))
        c_v = _cos(g_up, grad_vec(model, host, x, y, 'v'))
        c_o = _cos(g_up, grad_vec(model, host, x2, y2))
        rows.append((c_h, c_v, c_o))
        del g_up
    return rows


def summary(rows):
    c_flip = st.mean((h + v) / 2 for h, v, _ in rows)
    c_other = st.mean(o for _, _, o in rows)
    r = (c_flip - c_other) / (1 - c_other) if c_other < 1 else float('nan')
    return dict(c_h=st.mean(h for h, _, _ in rows), c_v=st.mean(v for _, v, _ in rows),
                c_flip=c_flip, c_other=c_other, r=r)


# ---------------------------------------------------------------- self-test (CPU)
class _TinyHost:
    def heads(self, out):
        return [out]

    def sup_loss(self, heads, y, *extra):
        return F.binary_cross_entropy_with_logits(heads[0], y)

    def set_drop_path(self, model, rate):
        return None


def _tiny(sym=None, seed=0):
    torch.manual_seed(seed)
    m = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(),
                      nn.Conv2d(8, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(),
                      nn.Conv2d(8, 1, 3, padding=1))
    if sym:
        dim = -1 if sym == 'h' else -2
        with torch.no_grad():
            for c in m:
                if isinstance(c, nn.Conv2d):
                    c.weight.copy_(0.5 * (c.weight + c.weight.flip(dim)))
    return m


def selftest():
    ok = True

    def check(name, cond, info=''):
        nonlocal ok
        ok = ok and bool(cond)
        print('{}  {}  {}'.format('PASS' if cond else 'FAIL', name, info))

    torch.manual_seed(1)
    pairs = [(torch.randn(4, 3, 24, 24), (torch.rand(4, 1, 24, 24) > 0.5).float(),
              torch.randn(4, 3, 24, 24), (torch.rand(4, 1, 24, 24) > 0.5).float()) for _ in range(3)]
    host = _TinyHost()
    # 1. Exact identity for a convolutional network with zero padding: flipping the input is
    #    mirroring every kernel, so g_flip(w) = M g_up(M w), M = mirror each kernel. This checks
    #    the flip-and-flip-back logic. (A mirror-symmetric network gives M g_up, not g_up, so
    #    its cosine is not 1 unless the gradient itself is symmetric.)
    for flip in ('h', 'v'):
        dim = -1 if flip == 'h' else -2
        m = _tiny(seed=5)
        mm = _tiny(seed=5)
        with torch.no_grad():
            for c in mm:
                if isinstance(c, nn.Conv2d):
                    c.weight.copy_(c.weight.flip(dim))
        for net in (m, mm):
            freeze_bn_stats(net)
            net.train()
        x, y = pairs[0][0], pairs[0][1]
        g_f = grad_vec(m, host, x, y, flip)
        mm.zero_grad()
        F.binary_cross_entropy_with_logits(mm(x), y).backward()
        g_ref = torch.cat([(p.grad.flip(dim) if p.dim() == 4 else p.grad).reshape(-1) for p in mm.parameters()])
        check('g_{}(w) = M g_up(M w) (flip logic)'.format(flip), torch.allclose(g_f, g_ref, atol=1e-6),
              'max diff %.2e' % float((g_f - g_ref).abs().max()))
    # 2. An ordinary network: cosines in [-1, 1], flips below 1, r computed as defined.
    m = _tiny()
    before = {k: v.clone() for k, v in m.state_dict().items()}
    rows = measure(m, host, pairs, 'cpu')
    s = summary(rows)
    check('ordinary network: flip cosines below 1', s['c_h'] < 0.9999 and s['c_v'] < 0.9999,
          'c_h %.4f c_v %.4f c_other %.4f r %.3f' % (s['c_h'], s['c_v'], s['c_other'], s['r']))
    check('r = (c_flip - c_other) / (1 - c_other)',
          abs(s['r'] - (s['c_flip'] - s['c_other']) / (1 - s['c_other'])) < 1e-12)
    # 3. Nothing is trained: weights and BatchNorm running statistics unchanged.
    after = m.state_dict()
    same = all(torch.equal(before[k], after[k]) for k in before if not k.endswith('num_batches_tracked'))
    check('weights and BatchNorm running statistics unchanged', same)
    # 4. Gradients match a direct autograd computation of the flipped view's loss.
    m2 = _tiny(seed=3)
    freeze_bn_stats(m2)
    m2.train()
    x, y = pairs[0][0], pairs[0][1]
    g = grad_vec(m2, host, x, y, 'h')
    m2.zero_grad()
    F.binary_cross_entropy_with_logits(torch.flip(m2(torch.flip(x, [-1])), [-1]), y).backward()
    g_ref = torch.cat([p.grad.reshape(-1) for p in m2.parameters()])
    check('flipped-view gradient equals a direct computation', torch.allclose(g, g_ref, atol=1e-7))
    print('SELFTEST', 'PASSED' if ok else 'FAILED')
    return ok


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--host', default='pranetv2')
    ap.add_argument('--host_root', default=None)
    ap.add_argument('--arm', default=None, help='views-alone arm (default: PRANETV2_S3 / S3)')
    ap.add_argument('--seeds', nargs='+', type=int, default=[1, 2, 3, 4, 5, 6])
    ap.add_argument('--stages', nargs='+', default=['init', 'final'], choices=['init', 'final'])
    ap.add_argument('--model_root', default='./model_pth')
    ap.add_argument('--images', default='./dataset/TrainDataset/images')
    ap.add_argument('--masks', default='./dataset/TrainDataset/masks')
    ap.add_argument('--n_pairs', type=int, default=16)
    ap.add_argument('--batch', type=int, default=None, help='default: the host recipe (8 PraNet-V2, 16 Polyp-PVT)')
    ap.add_argument('--size', type=int, default=352)
    ap.add_argument('--seed', type=int, default=0, help='which training images form the pairs')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--out', default='', help='TSV; rows are appended')
    ap.add_argument('--selftest', action='store_true')
    opt = ap.parse_args()
    if opt.selftest:
        sys.exit(0 if selftest() else 1)

    from hosts import get_host
    host = get_host(opt.host, opt.host_root)
    arm = opt.arm or VIEWS_ARM[opt.host]
    batch = opt.batch or BATCH[opt.host]
    pairs = load_pairs(opt.images, opt.masks, opt.n_pairs, batch, opt.size, opt.seed)
    print('== host {} | views arm {} | {} pairs of batches of {} at {} | seeds {} | device {}'.format(
        opt.host, arm, len(pairs), batch, opt.size, ' '.join(map(str, opt.seeds)), opt.device))
    header = 'host\tstage\tarm\tseed\tc_h\tc_v\tc_flip\tc_other\tr\tn_pairs\tbatch'
    lines, res = [], {}
    for stage in opt.stages:
        for seed in opt.seeds:
            torch.manual_seed(seed)
            model = host.build()
            if stage == 'final':
                ck = os.path.join(opt.model_root, '{}_s{}'.format(arm, seed), 'last.pth')
                if not os.path.isfile(ck):
                    print('!! {}: missing -- skipped'.format(ck))
                    continue
                model.load_state_dict(torch.load(ck, map_location='cpu'))
            s = summary(measure(model, host, pairs, opt.device))
            res.setdefault(stage, []).append(s['r'])
            print('  {:<5} seed {}  cos up-h {:+.3f}  up-v {:+.3f}  flip {:+.3f}  other batch {:+.3f}  r {:+.3f}'.format(
                stage, seed, s['c_h'], s['c_v'], s['c_flip'], s['c_other'], s['r']))
            lines.append('\t'.join(str(v) for v in [opt.host, stage, arm, seed] +
                                   ['%.5f' % s[k] for k in ('c_h', 'c_v', 'c_flip', 'c_other', 'r')] +
                                   [len(pairs), batch]))
            del model
            if opt.device.startswith('cuda'):
                torch.cuda.empty_cache()
    print()
    verdict = True
    for stage in opt.stages:
        rs = res.get(stage, [])
        med = st.median(rs) if rs else float('nan')
        verdict = verdict and bool(rs) and med >= R_MIN
        print('  {:<5} median r over {} seeds: {:+.3f}  (rule: >= {})'.format(stage, len(rs), med, R_MIN))
    print('VERDICT: {}'.format(
        'SCREEN the sharpness step (r >= %.1f at every stage)' % R_MIN if verdict and set(opt.stages) == {'init', 'final'}
        else 'DROP the sharpness step without a training run' if not verdict
        else 'incomplete: run both stages'))
    if opt.out and lines:
        new = not os.path.isfile(opt.out)
        with open(opt.out, 'a') as fh:
            fh.write(('' if not new else header + '\n') + '\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()

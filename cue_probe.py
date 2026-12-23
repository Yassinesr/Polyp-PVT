"""Which cue carries the flip bias: the polyp or its surroundings, and the polyp's shading? (DEC-36)

Each test image is shown in altered versions, built with its label. f = a flip of the whole image
(v upside-down, h left-right).

  A  polyp only: the polyp's box is flipped in place, everything else stays (soft seam). The label moves with it
  C  shading only: the linear brightness ramp across the polyp along the flip axis is reversed; shape, texture,
     colour, position and surroundings stay (fades out over a soft edge)

Dice of six versions: x, Cx, Ax and their whole-image flips fx, fCx, fAx (scored against the moved label).
The preference for upright, Dice(x) - Dice(fx), then splits exactly in two, twice, and the cost of the
editing itself (seam, clipping) cancels because every edit appears once with each sign:

  shading       = [(x - Cx) + (fCx - fx)] / 2      everything else = [(x - fCx) + (Cx - fx)] / 2
  polyp         = [(x - Ax) + (fAx - fx)] / 2      surroundings    = [(x - fAx) + (Ax - fx)] / 2

ramp = the ramp's size: log brightness per SD of polyp height (+ = brighter below) or width (+ = brighter right).

  python cue_probe.py --arm PVT_VANILLA --seeds 1 2 3 4 5 6 --out cue.tsv
  python cue_probe.py --selftest
"""
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F

from hosts import HOSTS, get_host
from cause_probe import TESTSETS, FLIPS, gap, images

FIELDS = ['checkpoint', 'set', 'image', 'flip', 'ramp', 'd_x', 'd_fx', 'd_Cx', 'd_fCx', 'd_Ax', 'd_fAx']
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def soft(m, k):
    """1 inside the mask, fading to 0 outside over about k pixels."""
    k = max(3, k) | 1
    d = m.float()                                    # square windows, one axis at a time
    for w, p in (((k, 1), (k // 2, 0)), ((1, k), (0, k // 2))):
        d = F.max_pool2d(d, w, 1, p)
    for w, p in (((k, 1), (k // 2, 0)), ((1, k), (0, k // 2))):
        d = F.avg_pool2d(d, w, 1, p, count_include_pad=False)
    return torch.maximum(d, m.float())


def ramp_edit(img, m, flip, change):
    """img (1,3,H,W) in 0-1, m (1,1,H,W) bool. b = the polyp's linear log-brightness ramp along the flip axis;
    adds change(b) to it and leaves the rest. Returns the image and b."""
    H, W = m.shape[-2:]
    ys, xs = torch.nonzero(m[0, 0], as_tuple=True)
    if len(ys) < 30:
        return img, float('nan')
    y0, x0, sy, sx = ys.double().mean(), xs.double().mean(), ys.double().std() + 1e-6, xs.double().std() + 1e-6
    lum = torch.log(img.mean(1)[0][ys, xs].double() + 0.05)
    B = torch.stack([torch.ones_like(lum), (xs - x0) / sx, (ys - y0) / sy], 1)
    co = torch.linalg.solve(B.T @ B + 1e-9 * torch.eye(3, dtype=B.dtype, device=B.device), B.T @ lum)
    if flip == 'v':
        b, t = co[2].item(), ((torch.arange(H, device=m.device) - y0) / sy).view(1, 1, H, 1)
    else:
        b, t = co[1].item(), ((torch.arange(W, device=m.device) - x0) / sx).view(1, 1, 1, W)
    g = (change(b) * t.clamp(-2.5, 2.5)).float() * soft(m, round(0.04 * min(H, W)))
    return (((img + 0.05) * torch.exp(g)) - 0.05).clamp(0, 1), b


def reverse_ramp(img, m, flip):
    return ramp_edit(img, m, flip, lambda b: -2 * b)


def flip_polyp(img, m, flip, pad=0.04):
    """Flips the polyp's box in place. Returns the image and the moved label."""
    H, W = m.shape[-2:]
    ys, xs = torch.nonzero(m[0, 0], as_tuple=True)
    p, ax = round(pad * min(H, W)), 2 if flip == 'v' else 3
    c = ys if flip == 'v' else xs
    lo, hi, n = int(c.min()), int(c.max()), m.shape[ax]
    p = min(p, lo, n - 1 - hi)                       # the box stays symmetric about the polyp's own extent
    idx = torch.arange(n, device=m.device)
    s = slice(lo - p, hi + p + 1)
    idx[s] = idx[s].flip(0)
    im2, m2 = img.index_select(ax, idx), m.index_select(ax, idx)
    w = soft(m | m2, max(3, p))
    return w * im2 + (1 - w) * img, m2


def versions(img, y, flip):
    f = FLIPS[flip]
    c, b = reverse_ramp(img, y, flip)
    a, ya = flip_polyp(img, y, flip)
    return b, [('x', img, y), ('fx', f(img), f(y)), ('Cx', c, y), ('fCx', f(c), f(y)), ('Ax', a, ya), ('fAx', f(a), f(ya))]


@torch.no_grad()
def probe(opt):
    from Test_maps import resolve_checkpoint
    host = get_host(opt.host, opt.host_root)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    names = ['%s_s%d' % (opt.arm, s) for s in opt.seeds]
    if os.path.isfile(opt.out) and {l.split('\t')[0] for l in open(opt.out)} & set(names):
        raise SystemExit('{} already holds rows of {}'.format(opt.out, opt.arm))
    cks = [resolve_checkpoint('model_pth/' + n) for n in names]
    mean, std, lines = MEAN.to(dev), STD.to(dev), []
    for n, ck in zip(names, cks):
        model = host.build()
        model.load_state_dict(torch.load(ck, map_location='cpu'))
        model.to(dev).eval()
        eff = {'v': [], 'h': []}
        for st, name, x, y in images(opt.test_path, opt.testsize, opt.sets, opt.limit):
            y = y.to(dev)
            if y.sum() < 30:
                continue
            img = (x.to(dev) * std + mean).clamp(0, 1)
            for flip in 'vh':
                b, vs = versions(img, y, flip)
                d = {k: 1 - gap(host.logit(host.heads(model((i - mean) / std))) > 0, t) for k, i, t in vs}
                lines.append('\t'.join([n, st, name, flip, '%.5f' % b] + ['%.4f' % d[k[2:]] for k in FIELDS[5:]]))
                eff[flip].append((d['x'] - d['fx'], (d['x'] - d['Cx'] + d['fCx'] - d['fx']) / 2, (d['x'] - d['Ax'] + d['fAx'] - d['fx']) / 2))
        print('== %s: %d images | ' % (n, len(eff['v'])) + ' | '.join('%s: preference %+.1f = shading %+.1f + rest; polyp %+.1f + surroundings'
              % ((k,) + tuple(100 * np.mean(e, 0))) for k, e in eff.items()), flush=True)
        del model
    new = not os.path.isfile(opt.out)
    with open(opt.out, 'a') as f:
        f.write(('\t'.join(FIELDS) + '\n' if new else '') + '\n'.join(lines) + '\n')


def selftest():
    yy, xx = torch.meshgrid(torch.arange(96.), torch.arange(120.), indexing='ij')
    m = (((yy - 40) / 18) ** 2 + ((xx - 70) / 14) ** 2 < 1)[None, None]
    img = (0.4 * torch.exp(0.2 * (yy - 40) / 9 * m[0, 0]) + 0.0)[None, None].repeat(1, 3, 1, 1)
    c, b = reverse_ramp(img, m, 'v')
    _, b2 = reverse_ramp(c, m, 'v')
    assert b > 0.1 and abs(b2 + b) < 0.02 * b, (b, b2)                         # the ramp is reversed, same size
    far = ~(soft(m, 4) > 0)
    assert torch.allclose(c[far.expand_as(c)], img[far.expand_as(c)], atol=1e-5)    # nothing changes elsewhere
    for f in 'vh':                                                          # editing then flipping = flipping then editing
        assert torch.allclose(FLIPS[f](reverse_ramp(img, m, f)[0]), reverse_ramp(FLIPS[f](img), FLIPS[f](m), f)[0], atol=1e-4)
    a, ma = flip_polyp(img, m, 'v')
    assert ma.sum() == m.sum() and abs(torch.nonzero(ma[0, 0])[:, 0].float().mean() - torch.nonzero(m[0, 0])[:, 0].float().mean()) < 1
    assert abs(reverse_ramp(a, ma, 'v')[1] + b) < 0.05 * b                       # the flipped polyp's ramp points the other way
    print('SELFTEST PASSED: ramp reversed exactly, surroundings untouched, polyp flipped in place')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm'); ap.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3, 4, 5, 6])
    ap.add_argument('--host', default='polyppvt', choices=sorted(HOSTS)); ap.add_argument('--host_root', default=None)
    ap.add_argument('--test_path', default='./dataset/TestDataset/'); ap.add_argument('--testsize', type=int, default=352)
    ap.add_argument('--sets', nargs='+', default=TESTSETS); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', default='cue.tsv'); ap.add_argument('--selftest', action='store_true')
    opt = ap.parse_args()
    selftest() if opt.selftest else probe(opt) if opt.arm else ap.error('--arm or --selftest')

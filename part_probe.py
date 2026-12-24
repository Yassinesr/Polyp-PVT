"""Which property of the polyp's appearance carries the upside-down bias? (DEC-37)

One ingredient of the polyp is turned in place at a time; the outline, the label and everything else stay. In log
colour, with a blur that only sees polyp pixels (or only rim pixels):

  light    smooth brightness and colour inside the polyp, curved shading included
  detail   the rest inside the polyp: texture, vessels, highlights
  rim      smooth brightness and colour of the band just outside the polyp
  all3     the three at once
  polyp    the whole polyp turned in place, outline included (cue_probe.py's A)

Every edit is made twice: upside-down (v) and, as the control, left-right (h). Both damage the image alike; only v
turns the ingredient's up and down. With pref(I) = Dice(I) - Dice(I flipped upside-down as a whole):

  part = [pref(h-edited) - pref(v-edited)] / 2

An edit that only damages the image scores 0. If the ingredient carries the whole preference, v-editing reverses it.

  python part_probe.py --arm PVT_VANILLA --seeds 1 2 3 4 5 6 --out part.tsv
  python part_probe.py --selftest
"""
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F

from hosts import HOSTS, get_host
from cause_probe import TESTSETS, FLIPS, gap, images
from cue_probe import MEAN, STD, flip_polyp, soft

EDITS = ['light', 'detail', 'rim', 'all3', 'polyp']
FIELDS = ['checkpoint', 'set', 'image', 'd_x', 'd_fx'] + [p + e + a for e in EDITS for a in ('_v', '_h') for p in ('d_', 'd_f_')]
f = FLIPS['v']


def blur(q, sigma):
    r = max(1, int(3 * sigma))
    t = torch.arange(-r, r + 1, device=q.device, dtype=q.dtype)
    k = torch.exp(-t ** 2 / (2 * sigma ** 2)); k = k / k.sum()
    c = q.shape[1]
    q = F.conv2d(q, k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), padding=(r, 0), groups=c)
    return F.conv2d(q, k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), padding=(0, r), groups=c)


def smooth(q, w, sigma):
    """Blur of q that only sees the pixels where w is 1, extended beyond them; the mean where none is near."""
    n, mean = blur(w, sigma), (q * w).sum((2, 3), keepdim=True) / w.sum()
    return torch.where(n > 1e-3, blur(q * w, sigma) / n.clamp_min(1e-3), mean)


def turn(m):
    """Row index that turns the polyp's own extent upside-down (rows outside it follow by reflection, clamped)."""
    ys = torch.nonzero(m[0, 0])[:, 0]
    return (int(ys.min()) + int(ys.max()) - torch.arange(m.shape[2], device=m.device)).clamp(0, m.shape[2] - 1)


def edits(img, m, axis='v'):
    """{name: (image, label)} for one image (1,3,H,W) in 0-1 and its label (1,1,H,W) bool."""
    if axis == 'h':
        return {k: (i.transpose(2, 3), t.transpose(2, 3)) for k, (i, t) in edits(img.transpose(2, 3), m.transpose(2, 3)).items()}
    X, M = torch.log(img.double() + 0.05), m.double()
    band = soft(m, round(0.04 * min(m.shape[-2:]))).double()
    O = ((band > 0) & ~m).double()
    sg, t, edge = 0.15 * float(M.sum()) ** 0.5, turn(m), blur(M, 2.0)
    inside, outside = (2 * edge - 1).clamp(0, 1) * M, (1 - 2 * edge).clamp(0, 1) * (1 - M) * band      # fade out at the outline
    v = lambda q: q.index_select(2, t)
    low, ring = smooth(X, M, sg), smooth(X, O, sg) if O.sum() > 0 else X * 0
    d = (X - low) * M
    D = {'light': inside * (v(low) - low), 'detail': inside * (v(d) - d), 'rim': outside * (v(ring) - ring)}
    D['all3'] = sum(D.values())
    out = {k: ((torch.exp(X + q) - 0.05).clamp(0, 1).float(), m) for k, q in D.items()}
    out['polyp'] = flip_polyp(img, m, 'v')
    return out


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
        dice = lambda i, y: 1 - gap(host.logit(host.heads(model((i - mean) / std))) > 0, y)
        P = []
        for st, name, x, y in images(opt.test_path, opt.testsize, opt.sets, opt.limit):
            y = y.to(dev)
            if y.sum() < 30:
                continue
            img = (x.to(dev) * std + mean).clamp(0, 1)
            r = [dice(img, y), dice(f(img), f(y))]
            ev, eh = edits(img, y, 'v'), edits(img, y, 'h')
            for e in EDITS:
                for i, t in (ev[e], eh[e]):
                    r += [dice(i, t), dice(f(i), f(t))]
            lines.append('\t'.join([n, st, name] + ['%.4f' % q for q in r]))
            P.append([r[0] - r[1]] + [((r[4 + 4 * k] - r[5 + 4 * k]) - (r[2 + 4 * k] - r[3 + 4 * k])) / 2 for k in range(len(EDITS))])
        print('== %s: %d images | preference %+.2f | ' % (n, len(P), 100 * np.mean(P, 0)[0])
              + ' '.join('%s %+.2f' % (e, 100 * q) for e, q in zip(EDITS, np.mean(P, 0)[1:])), flush=True)
        del model
    new = not os.path.isfile(opt.out)
    with open(opt.out, 'a') as g:
        g.write(('\t'.join(FIELDS) + '\n' if new else '') + '\n'.join(lines) + '\n')


def selftest():
    torch.manual_seed(0)
    yy, xx = torch.meshgrid(torch.arange(120.), torch.arange(140.), indexing='ij')
    q = ((yy - 59.5) / 24) ** 2 + ((xx - 69.5) / 20) ** 2
    m = (q < 1)[None, None]
    flat = torch.full((1, 3, 120, 140), 0.4)
    img = (flat * torch.exp(0.3 * (yy - 59.5) / 24 * (q < 1)))                               # brighter below, nothing else
    E, H = edits(img, m), edits(img, m, 'h')
    ch = {k: (v[0] - img).abs().max().item() for k, v in E.items()}
    assert ch['light'] > 0.1 and ch['rim'] < 1e-3 and ch['detail'] < 0.6 * ch['light'], ch
    assert (H['light'][0] - img).abs().max() < 0.01                                          # the control leaves up and down alone
    deep = (blur(m.double(), 2.0) > 0.999).expand_as(img)
    assert (E['all3'][0] - f(img))[deep].abs().max() < 0.02                                  # symmetric outline: a true flip
    ins = m.expand_as(img)
    assert (E['light'][0] - img)[~ins].abs().max() < 1e-6 and (E['rim'][0] - img)[ins].abs().max() < 1e-6
    img = torch.rand(1, 3, 120, 140) * 0.3 + 0.3
    m2 = ((q < 1) & ~((yy > 70) & (xx > 75)))[None, None]                                     # lopsided outline
    for ax in 'vh':
        a, b = edits(img, m2, ax), edits(f(img), f(m2), ax)
        for k in a:                                                                          # edit then flip = flip then edit
            assert torch.allclose(f(a[k][0]), b[k][0], atol=2e-4) and torch.equal(f(a[k][1]), b[k][1]), (ax, k)
    print('SELFTEST PASSED: each edit touches only its ingredient, the control keeps up and down, edits commute with the flip')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm'); ap.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3, 4, 5, 6])
    ap.add_argument('--host', default='polyppvt', choices=sorted(HOSTS)); ap.add_argument('--host_root', default=None)
    ap.add_argument('--test_path', default='./dataset/TestDataset/'); ap.add_argument('--testsize', type=int, default=352)
    ap.add_argument('--sets', nargs='+', default=TESTSETS); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', default='part.tsv'); ap.add_argument('--selftest', action='store_true')
    opt = ap.parse_args()
    selftest() if opt.selftest else probe(opt) if opt.arm else ap.error('--arm or --selftest')

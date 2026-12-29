"""Preference for upright on the real, upright test images, best and last epoch (DEC-39). Inference only.

Same masks and Dice as cause_probe.py. One row per run, epoch and image.
  python mix_probe.py --host polyppvt --arms PVT_VANILLA:6 PVT_VANILLA_MIX25:3 ... --out mix_pvt.tsv
ARM:n = seeds 1..n. Each run is looked for in every --roots folder. A missing best epoch stops the
probe before any work; a missing last.pth is allowed only for the old arms and is printed.
"""
import argparse
import os

import numpy as np
import torch

from cause_probe import FLIPS, TESTSETS, gap, images
from hosts import HOSTS, get_host

FIELDS = ['checkpoint', 'epoch', 'set', 'image', 'dice_u', 'dice_h', 'dice_v', 'gap_h', 'gap_v']


def find(run, f, roots):
    c = [p for p in (os.path.join(r, run, f) for r in roots) if os.path.isfile(p)]
    assert len({os.path.realpath(p) for p in c}) <= 1, 'found twice: {}'.format(c)
    return c[0] if c else None


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', nargs='+', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--host', default='polyppvt', choices=sorted(HOSTS)); ap.add_argument('--host_root', default=None)
    ap.add_argument('--roots', nargs='+', default=['model_pth', '../Polyp-PVT/model_pth'])
    ap.add_argument('--test_path', default='./dataset/TestDataset/'); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--sets', nargs='+', default=TESTSETS); ap.add_argument('--best_only', type=int, default=0)
    o = ap.parse_args()
    assert not os.path.exists(o.out), o.out + ' exists'
    jobs, bad = [], []
    for a in o.arms:
        a, n = a.split(':')
        for s in range(1, int(n) + 1):
            for ep, f in (('best', 'PolypPVT.pth'), ('last', 'last.pth'))[:1 if o.best_only else 2]:
                run = '%s_s%d' % (a, s); p = find(run, f, o.roots)
                if p: jobs.append((run, ep, p))
                elif ep == 'best' or '_MIX' in a: bad.append(run + '/' + f)
                else: print('no last epoch kept for', run)
    if bad: raise SystemExit('MISSING: ' + ' '.join(bad))
    host = get_host(o.host, o.host_root); dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    data = [(s, n, x, y) for s, n, x, y in images(o.test_path, 352, o.sets, o.limit)]
    lines = []
    for run, ep, p in jobs:
        model = host.build(); model.load_state_dict(torch.load(p, map_location='cpu')); model.to(dev).eval()
        f = lambda t: host.logit(host.heads(model(t))) > 0
        v = []
        for st, name, x, y in data:
            x, y = x.to(dev), y.to(dev); u = f(x); h, w = (F(f(F(x))) for F in (FLIPS['h'], FLIPS['v']))
            v.append([1 - gap(u, y), 1 - gap(h, y), 1 - gap(w, y), gap(u, h), gap(u, w)])
            lines.append('\t'.join([run, ep, st, name] + ['%.4f' % q for q in v[-1]]))
        m = 100 * np.mean(v, 0)
        print('== %s %s: %d images | Dice upright %.1f, upside-down %.1f, preference %+.2f | index %.1f'
              % (run, ep, len(v), m[0], m[2], m[0] - m[2], (m[3] + m[4]) / 2), flush=True)
        del model
    with open(o.out, 'w') as g: g.write('\t'.join(FIELDS) + '\n' + '\n'.join(lines) + '\n')
    print('WROTE {}: {} rows, {} checkpoints'.format(o.out, len(lines), len(jobs)))


if __name__ == '__main__':
    main()

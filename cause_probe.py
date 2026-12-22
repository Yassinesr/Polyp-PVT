"""What drives the flip bias? Inference-only causal tests (DEC-35).

Per image and checkpoint (--out, one TSV):
  dice_u, dice_h, dice_v   Dice of the upright view and of each flipped view, flipped back:
                           is upright better (a preference), or only different (instability)?
  gap_h, gap_v             mask change under each flip, 1 - Dice (as flip_gap.py)
  sh4, sh16, sh31          mask change under diagonal shifts of 4, 16 and 31 px, on the overlap.
                           A flip moves the sampling grid of the strided layers by at most 31 px,
                           so these bound what the grid alone can do
  dec_h, dec_v             decoder only: the upright image's encoder features, flipped, through the
                           decoder. Any change is made by the decoder
  enc_h, enc_v             encoder only: the flipped image's features, flipped back, through the
                           upright decoder. Any change is made by the encoder
  st1 .. st4               only encoder stage k taken from the flipped image (mean of both flips)

Masks (--masks DIR, <arm>.npz) feed the second step, over seeds and arms:
  python cause_probe.py --pairs DIR/A.npz DIR/B.npz ... --out cause_pairs.tsv
With d_s = upright mask - flipped-back mask of seed s, per image and flip:
  cross     mean of <d_s, d_t> over different seeds (one arm) or all seeds (two arms), over the mask size
  own       mean of <d_s, d_s>, same scale (one arm). cross / own = the systematic share:
            1 = every seed makes the same change, 0 = the change is random from seed to seed
  seed_gap  1 - Dice between the upright masks of different seeds: how far retraining moves the mask

Usage:
  python cause_probe.py --arm PVT_VANILLA --seeds 1 2 3 4 5 6 --out cause.tsv --masks cause_masks
  python cause_probe.py --host pranetv2 --arm PRANETV2_VANILLA --seeds 1 2 3 4 5 6 ...
  python cause_probe.py --selftest
"""
import argparse
import itertools
import os

import numpy as np
import torch
import torch.nn.functional as F

from hosts import HOSTS, get_host

TESTSETS = ['CVC-300', 'CVC-ClinicDB', 'Kvasir', 'CVC-ColonDB', 'ETIS-LaribPolypDB']
FIELDS = ['checkpoint', 'set', 'image', 'dice_u', 'dice_h', 'dice_v', 'gap_h', 'gap_v', 'sh4', 'sh16', 'sh31',
          'dec_h', 'dec_v', 'enc_h', 'enc_v', 'st1', 'st2', 'st3', 'st4']
PFIELDS = ['arm_a', 'arm_b', 'set', 'image', 'flip', 'cross', 'own', 'seed_gap']
FLIPS = {'h': lambda t: torch.flip(t, [3]), 'v': lambda t: torch.flip(t, [2])}


class Tap:
    """Read the encoder's stage outputs, or replace them, for each host's own forward."""

    def __init__(self, model):
        enc = getattr(model, 'shared_encoder', None)
        enc = getattr(model, 'backbone', None) if enc is None else enc
        if enc is None:
            raise SystemExit('no encoder known for this host')
        self.put, self.got = None, {}
        if hasattr(enc, 'layer4'):                       # PraNet-V2 calls the Res2Net stages one by one;
            self.stages = [2, 3, 4]                      # its decoder reads stages 2-4 only
            for k in self.stages:
                getattr(enc, 'layer%d' % k).register_forward_hook(self._stage(k))
        else:                                            # PVTv2: one call returns the four maps
            self.stages = [1, 2, 3, 4]
            enc.register_forward_hook(self._all)

    def _stage(self, k):
        def hook(m, i, o):
            self.got[k] = o
            return None if self.put is None else self.put[k].clone()
        return hook

    def _all(self, m, i, o):
        order = sorted(range(4), key=lambda j: -o[j].shape[-1])      # stage 1 = the largest map, in any order
        self.got = {k + 1: o[j] for k, j in enumerate(order)}
        if self.put is None:
            return None
        new = list(o)
        for k, j in enumerate(order):
            new[j] = self.put[k + 1].clone()
        return new


def gap(a, b):
    return 1.0 - (2.0 * (a & b).sum().item() + 1.0) / (a.sum().item() + b.sum().item() + 1.0)


def image_row(run, tap, x, y):
    """run(x) -> logit map. Returns the row and the three masks (upright, h, v)."""
    def mask(inp, put=None):
        tap.put = put
        m = run(inp) > 0                                 # probability > 0.5
        tap.put = None
        return m
    u = mask(x)
    fu = {k: tap.got[k].clone() for k in tap.stages}
    r, ms, st = {'dice_u': 1 - gap(u, y)}, [u], {k: [] for k in tap.stages}
    for n, f in FLIPS.items():
        m = f(mask(f(x)))
        ff = {k: f(tap.got[k]).clone() for k in tap.stages}        # the flipped image's features, flipped back
        ms.append(m)
        r['dice_' + n], r['gap_' + n] = 1 - gap(m, y), gap(u, m)
        r['dec_' + n] = gap(u, f(mask(x, {k: f(v) for k, v in fu.items()})))
        r['enc_' + n] = gap(u, mask(x, ff))
        for k in tap.stages:
            st[k].append(gap(u, mask(x, {**fu, k: ff[k]})))
    for k in (1, 2, 3, 4):
        r['st%d' % k] = float(np.mean(st[k])) if k in st else float('nan')
    for s in (4, 16, 31):
        m = torch.roll(mask(torch.roll(x, (s, s), (2, 3))), (-s, -s), (2, 3))
        c = (Ellipsis, slice(s, -s), slice(s, -s))
        r['sh%d' % s] = gap(u[c], m[c])
    return r, ms


def images(test_path, testsize, sets, limit=0):
    from utils.dataloader import test_dataset
    for s in sets:
        d = os.path.join(test_path, s)
        ld = test_dataset(os.path.join(d, 'images/'), os.path.join(d, 'masks/'), testsize)
        for i in range(min(ld.size, limit) if limit else ld.size):
            image, gt, name = ld.load_data()
            g = np.asarray(gt, np.float32)
            g = torch.from_numpy(g / (g.max() + 1e-8))[None, None]
            yield s, name, image, F.interpolate(g, size=image.shape[-2:], mode='nearest') > 0.5


@torch.no_grad()
def probe(opt):
    from Test_maps import resolve_checkpoint
    host = get_host(opt.host, opt.host_root)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    if os.path.isfile(opt.out):
        done = {l.split('\t')[0] for l in open(opt.out)}
        if any('%s_s%d' % (opt.arm, s) in done for s in opt.seeds):
            raise SystemExit('{} already holds rows of {}'.format(opt.out, opt.arm))
    cks = [resolve_checkpoint('model_pth/%s_s%d' % (opt.arm, s)) for s in opt.seeds]     # all there, before any work
    keys, bits, lines = None, [], []
    for s, ck in zip(opt.seeds, cks):
        model = host.build()
        model.load_state_dict(torch.load(ck, map_location='cpu'))
        model.to(dev).eval()
        tap, ks, bs, rows = Tap(model), [], [], []
        for st, name, x, y in images(opt.test_path, opt.testsize, opt.sets, opt.limit):
            r, ms = image_row(lambda t: host.logit(host.heads(model(t))), tap, x.to(dev), y.to(dev))
            r.update(checkpoint='%s_s%d' % (opt.arm, s), set=st, image=name)
            rows.append(r)
            ks.append(st + '/' + name)
            bs.append(np.packbits(torch.stack([m[0, 0] for m in ms]).cpu().numpy().reshape(3, -1), axis=1))
        assert keys is None or keys == ks
        keys = ks
        bits.append(np.stack(bs))
        lines += ['\t'.join('%.4f' % r[k] if isinstance(r[k], float) else str(r[k]) for k in FIELDS) for r in rows]
        m = {k: 100 * np.nanmean([r[k] for r in rows]) for k in FIELDS[3:]}
        print('== %s_s%d: %d images | Dice upright %.1f, h %.1f, v %.1f | flips %.1f | shifts %.1f %.1f %.1f | '
              'decoder only %.1f | encoder only %.1f' % (opt.arm, s, len(rows), m['dice_u'], m['dice_h'], m['dice_v'],
              (m['gap_h'] + m['gap_v']) / 2, m['sh4'], m['sh16'], m['sh31'], (m['dec_h'] + m['dec_v']) / 2,
              (m['enc_h'] + m['enc_v']) / 2), flush=True)
        del model
    new = not os.path.isfile(opt.out)
    with open(opt.out, 'a') as f:                        # written once the whole arm is done
        f.write(('\t'.join(FIELDS) + '\n' if new else '') + '\n'.join(lines) + '\n')
    os.makedirs(opt.masks, exist_ok=True)
    np.savez_compressed(os.path.join(opt.masks, opt.arm + '.npz'), bits=np.stack(bits), keys=np.array(keys),
                        px=opt.testsize ** 2)


def pair_rows(A, B, same):
    """A, B: (seeds, 3 views, pixels) booleans of one image. Yields flip, cross, own, seed_gap."""
    A, B = A.astype(np.float32), B.astype(np.float32)
    seed_gap = float('nan')
    if same:
        u, n = A[:, 0], len(A)
        a = u.sum(1)
        seed_gap = float(np.mean([1 - (2 * (u[i] @ u[j]) + 1) / (a[i] + a[j] + 1)
                                  for i, j in itertools.combinations(range(n), 2)]))
    for k, name in ((1, 'h'), (2, 'v')):
        da, db = A[:, 0] - A[:, k], B[:, 0] - B[:, k]
        size = np.sqrt((A[:, 0].sum(1) + A[:, k].sum(1)).mean() * (B[:, 0].sum(1) + B[:, k].sum(1)).mean()) + 1
        G = da @ db.T
        if same:
            n = len(da)
            yield name, (G.sum() - np.trace(G)) / (n * (n - 1)) / size, np.trace(G) / n / size, seed_gap
        else:
            yield name, G.mean() / size, float('nan'), seed_gap


def pairs(opt):
    Z = {}
    for p in opt.pairs:
        z = np.load(p)
        Z[os.path.basename(p)[:-4]] = (z['bits'], [str(k) for k in z['keys']], int(z['px']))
    keys, px = next(iter(Z.values()))[1:]
    assert all(v[1] == keys and v[2] == px for v in Z.values()), 'the arms were probed on different images'
    with open(opt.out, 'w') as f:
        f.write('\t'.join(PFIELDS) + '\n')
        for i, key in enumerate(keys):
            M = {a: np.unpackbits(v[0][:, i], axis=2, count=px) for a, v in Z.items()}
            for a, b in itertools.combinations_with_replacement(M, 2):
                for flip, c, o, g in pair_rows(M[a], M[b], a == b):
                    f.write('\t'.join([a, b, *key.split('/', 1), flip, '%.6f' % c, '%.6f' % o, '%.6f' % g]) + '\n')
    print('wrote', opt.out)


def selftest():
    class Enc(torch.nn.Module):
        def __init__(s, odd): super().__init__(); s.odd = odd
        def forward(s, x):
            z = x[:, :1] + (0.8 * torch.roll(x[:, :1], 3, 3) if s.odd else 0)      # odd: looks to one side
            return [F.avg_pool2d(z, k) for k in (4, 8, 16, 32)]
    class Net(torch.nn.Module):
        def __init__(s, e, d): super().__init__(); s.backbone, s.d = Enc(e), d
        def forward(s, x):
            z = sum(F.interpolate(f, size=x.shape[-2:]) for f in s.backbone(x))
            return z + (0.8 * torch.roll(z, 16, 3) if s.d else 0)
    torch.manual_seed(0)
    x = F.interpolate(torch.randn(1, 3, 12, 12), size=96, mode='bilinear')
    y = x[:, :1] > 0
    for e, d in ((0, 0), (1, 0), (0, 1)):
        n = Net(e, d); r, _ = image_row(n, Tap(n), x, y)
        assert r['gap_v'] == 0 and (r['gap_h'] > 0) == bool(e or d), r
        assert (r['dec_h'] > 0) == bool(d) and (r['enc_h'] > 0) == bool(e), (e, d, r)     # the right culprit is named
    rng = np.random.default_rng(0)
    base = np.zeros((6, 3, 400), bool); base[:, 0, :200] = 1; base[:, 1, :100] = 1; base[:, 2, :200] = 1
    (h, c, o, _), (v, cv, ov, _) = pair_rows(base, base, True)
    assert abs(c / o - 1) < 1e-6 and cv == 0 and ov == 0                                # same change in every seed
    rnd = rng.random((6, 3, 40000)) > .5
    (_, c, o, _), _ = pair_rows(rnd, rnd, True)
    assert abs(c / o) < 0.02                                                            # random change
    rev = base.copy(); rev[:, [0, 1]] = base[:, [1, 0]]
    assert next(iter(pair_rows(base, rev, False)))[1] < 0                               # reversed direction
    print('SELFTEST PASSED: encoder and decoder culprits separated; systematic 1, random 0, reversed negative')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm'); ap.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3, 4, 5, 6])
    ap.add_argument('--host', default='polyppvt', choices=sorted(HOSTS)); ap.add_argument('--host_root', default=None)
    ap.add_argument('--test_path', default='./dataset/TestDataset/'); ap.add_argument('--testsize', type=int, default=352)
    ap.add_argument('--sets', nargs='+', default=TESTSETS); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', default='cause.tsv'); ap.add_argument('--masks', default='cause_masks')
    ap.add_argument('--pairs', nargs='+'); ap.add_argument('--selftest', action='store_true')
    opt = ap.parse_args()
    if opt.selftest: selftest()
    elif opt.pairs: pairs(opt)
    elif opt.arm: probe(opt)
    else: ap.error('--arm, --pairs or --selftest')

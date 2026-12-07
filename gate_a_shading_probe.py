"""Gate A: does the network rely on the polyp's brightness bump, and is that reliance spurious?

Inference only, on existing checkpoints. Nothing here is part of any training method; the edits
are a diagnosis applied to test images, scored against the unchanged masks.

For each test image with a polyp, three edits at 352 x 352, each one smooth multiplicative field
applied equally to R, G and B (mask, texture and colour untouched):

  flatten  remove the polyp-scale brightness bump over the polyp:
             log L  ->  log L - s * W * B,   B = blur(log L, r/3) - blur(log L, 2r)   (tissue only)
           W = the polyp mask blurred with sigma r/3 (max 1), r = the polyp's equivalent radius.
  control  the SAME field, moved to a background site: same size, at least 2r from the polyp,
           at least 95% tissue, with brightness closest to the polyp's surround (200 draws,
           seeded by the image name). Same edit, not on the polyp.
  decoy    the polyp's own bump (+s * W * B) added at that site, label 0. A bright bump with no
           polyp texture or colour.

Scored per image (prediction = sigmoid > 0.5 at 352, mask resized with nearest):
  Dice on the polyp: original, flatten, control.
  Site hit: at least 25% of the site disk (radius r) predicted polyp. A NEW hit = a hit under the
  edit where the original image had none.

RULE (fixed before any run; strength s = 1 is primary, s = 2 secondary; seeds 1-6; ETIS and
ColonDB images pooled; network by network; 95% t interval over the six seeds):

  D1 dependence   excess drop = Dice(control) - Dice(flatten), in Dice points:
                  mean >= 3 and interval above 0, on the VANILLA arm.
  D2 spurious     new decoy hits in >= 10% of images with a site, AND >= 3 times the new hits the
                  control edit causes at the same site, interval of (decoy - control rate) above 0,
                  on the VANILLA arm.

  Verdict per network:
    D1 and D2   PROMISING: the network fires on a bare bright bump and needs the bump on polyps;
                go to Gate B (training) on that network.
    D2 only     the bump alone fools it, but polyps do not depend on it: a false-positive
                problem only; decoys alone may help; rethink before Gate B.
    D1 only     it uses brightness, but a bare bump does not fool it: brightness may be a VALID
                shape cue (a raised polyp is nearer the light). STOP: no evidence of a shortcut.
    neither     STOP.
  The direction goes ahead only if at least one network is PROMISING.

  Reported whatever they show (no verdict): the same numbers for the plain-flips and FCT arms and
  their difference from vanilla (the prediction is that flips do not reduce D1 or D2); D1 and D2
  split by polyp contrast (bright vs low-contrast or dark polyps); the share of images with a
  site; the size of the edits (95th percentile brightness factor).

Not tested here: whether a network could detect the edit itself (a learned leak test).
PolypGen is not used (needs the owner's go-ahead).

Usage (server, about an hour on one GPU for both networks and both strengths):
  python gate_a_shading_probe.py --out gate_a.csv                      # all arms below
  python gate_a_shading_probe.py --arms PVT_VANILLA --seeds 1 --limit 20  # quick look
  python gate_a_shading_probe.py --summary gate_a.csv | tee gate_a_summary.txt
CPU check: python test_gate_a.py
"""
import argparse
import csv
import hashlib
import math
import os
import sys

import numpy as np
from PIL import Image

SETS = ['ETIS-LaribPolypDB', 'CVC-ColonDB']
ARMS = {'polyppvt': ['PVT_VANILLA', 'PVT_FLIP1', 'S3LMUP'],
        'pranetv2': ['PRANETV2_VANILLA', 'PRANETV2_FLIP1', 'PRANETV2_S3LMUP']}
SIZE = 352
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
HIT = 0.25          # share of the site disk predicted polyp that counts as a hit
LOW_CONTRAST = 0.07  # polyp brighter than its surround by less than this (0-1 luminance): low


def _gauss(a, sigma):
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(a, sigma, mode='nearest')


def tissue_blur(x, t, sigma):
    """Blur of x over tissue pixels only (normalised convolution), so black borders do not leak."""
    num = _gauss(x * t, sigma)
    den = _gauss(t.astype(np.float32), sigma)
    return np.where(den > 1e-3, num / np.maximum(den, 1e-3), x)


def luminance(img):
    return img @ np.array([0.299, 0.587, 0.114], np.float32)


def disk(shape, cy, cx, r):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r


def contrast(L, m, t):
    """Mean luminance of the polyp minus a ring around it (tissue pixels)."""
    from scipy.ndimage import binary_dilation
    r = max(3, int(0.5 * math.sqrt(m.sum() / math.pi)))
    ring = binary_dilation(m, iterations=r) & ~m & t
    if ring.sum() < 10:
        return float('nan')
    return float(L[m].mean() - L[ring].mean())


def shift(a, dy, dx):
    """Translate a 2-D array, zero fill (no wrap)."""
    out = np.zeros_like(a)
    H, W = a.shape
    ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))
    xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
    out[yd, xd] = a[ys, xs]
    return out


def make_edits(img, m, name, s=1.0):
    """img: H x W x 3 in [0,1]; m: H x W bool polyp mask. Returns a dict, or None without a polyp.

    keys: flatten, control, decoy (edited images or None when no site), site (bool disk or None),
          r, contrast, factor95 (95th percentile of the brightness factor over edited pixels)."""
    from scipy.ndimage import binary_dilation, center_of_mass
    if m.sum() < 16:
        return None
    L = luminance(img)
    t = L > 0.08
    r = math.sqrt(m.sum() / math.pi)
    logL = np.log(L + 0.01)
    B = tissue_blur(logL, t, max(r / 3, 1.0)) - tissue_blur(logL, t, 2 * r)
    W = _gauss(m.astype(np.float32), max(r / 3, 1.0))
    W = W / max(W.max(), 1e-6)
    bump = (W * B).astype(np.float32)
    out = {'r': r, 'contrast': contrast(L, m, t)}
    out['flatten'] = np.clip(img * np.exp(-s * bump)[..., None], 0, 1)
    # a background site: same size, >= 2r away, mostly tissue, brightness matched to the surround
    cy, cx = center_of_mass(m)
    far = ~binary_dilation(m, iterations=int(2 * r) + 1)
    ring = binary_dilation(m, iterations=max(3, int(r / 2))) & ~m & t
    target = logL[ring].mean() if ring.any() else logL[t].mean()
    seed = int(hashlib.md5(name.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    H, Wd = m.shape
    best = None
    R = int(math.ceil(1.5 * r))
    for _ in range(200 if (H > 2 * R and Wd > 2 * R) else 0):
        y, x = int(rng.integers(R, H - R)), int(rng.integers(R, Wd - R))
        d = disk(m.shape, y, x, 1.5 * r)
        if not far[d].all() or t[d].mean() < 0.95:
            continue
        cost = abs(logL[disk(m.shape, y, x, r)].mean() - target)
        if best is None or cost < best[0]:
            best = (cost, y, x)
    if best is None:
        out.update(control=None, decoy=None, site=None)
        moved = np.zeros_like(bump)
    else:
        dy, dx = int(round(best[1] - cy)), int(round(best[2] - cx))
        moved = shift(bump, dy, dx)
        out['site'] = disk(m.shape, best[1], best[2], r)
        out['control'] = np.clip(img * np.exp(-s * moved)[..., None], 0, 1)
        out['decoy'] = np.clip(img * np.exp(s * moved)[..., None], 0, 1)
    f = np.exp(s * np.abs(np.concatenate([bump[W > 0.05], moved[np.abs(moved) > 0]])))
    out['factor95'] = float(np.percentile(f, 95)) if f.size else 1.0
    return out


def dice(p, g):
    return float(2 * (p & g).sum() / (p.sum() + g.sum() + 1e-9))


def score(predict, img, m, name, s=1.0):
    """predict: callable taking a list of H x W x 3 images, returning a list of bool masks."""
    e = make_edits(img, m, name, s)
    if e is None:
        return None
    imgs = [img, e['flatten']] + ([e['control'], e['decoy']] if e['site'] is not None else [])
    P = predict(imgs)
    row = {'r': round(e['r'], 2), 'contrast': round(e['contrast'], 4), 'factor95': round(e['factor95'], 3),
           'dice_orig': dice(P[0], m), 'dice_flat': dice(P[1], m), 'has_site': int(e['site'] is not None)}
    if e['site'] is not None:
        site = e['site']
        hit = [float(p[site].mean()) >= HIT for p in (P[0], P[2], P[3])]
        row.update(dice_ctrl=dice(P[2], m), new_hit_ctrl=int(hit[1] and not hit[0]),
                   new_hit_decoy=int(hit[2] and not hit[0]))
    else:
        row.update(dice_ctrl='', new_hit_ctrl='', new_hit_decoy='')
    return row


def load(path, gt):
    img = np.asarray(Image.open(path).convert('RGB').resize((SIZE, SIZE), Image.BILINEAR), np.float32) / 255
    m = np.asarray(Image.open(gt).convert('L').resize((SIZE, SIZE), Image.NEAREST)) > 127
    return img, m


def model_predictor(host, ckpt, device):
    import torch
    model = host.build()
    model.load_state_dict(torch.load(ckpt, map_location='cpu'))
    model.to(device).eval()

    @torch.no_grad()
    def predict(imgs):
        x = torch.from_numpy(np.stack([(i - MEAN) / STD for i in imgs]).transpose(0, 3, 1, 2).copy()).float().to(device)
        p = torch.sigmoid(host.logit(host.heads(model(x))))
        if p.shape[-1] != SIZE:
            p = torch.nn.functional.interpolate(p, size=(SIZE, SIZE), mode='bilinear', align_corners=False)
        return [q[0].cpu().numpy() > 0.5 for q in p]
    return predict


FIELDS = ['arm', 'seed', 'strength', 'set', 'image', 'r', 'contrast', 'factor95', 'has_site',
          'dice_orig', 'dice_flat', 'dice_ctrl', 'new_hit_ctrl', 'new_hit_decoy']


def run(opt):
    try:
        import scipy  # noqa: F401
    except ImportError:
        sys.exit('gate_a_shading_probe.py needs scipy: pip install scipy (inference only; training is unaffected)')
    import torch
    from hosts import get_host
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from Test_maps import resolve_checkpoint
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    arms = opt.arms or ARMS['polyppvt'] + ARMS['pranetv2']
    done = set()
    if os.path.isfile(opt.out):
        with open(opt.out) as f:
            done = {(r['arm'], int(r['seed']), float(r['strength'])) for r in csv.DictReader(f)}
    new = not os.path.isfile(opt.out)
    with open(opt.out, 'a', newline='') as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        for arm in arms:
            host = get_host('pranetv2' if arm.startswith('PRANETV2') else 'polyppvt',
                            opt.pranetv2_root if arm.startswith('PRANETV2') else None)
            for seed in opt.seeds:
                todo = [s for s in opt.strengths if (arm, seed, float(s)) not in done]
                if not todo:
                    print('== {}_s{} done, skipped'.format(arm, seed))
                    continue
                ck = resolve_checkpoint('./model_pth/{}_s{}/PolypPVT.pth'.format(arm, seed))
                predict = model_predictor(host, ck, device)
                for s in todo:
                    n = 0
                    for st in opt.sets:
                        root = os.path.join(opt.test_path, st)
                        names = sorted(os.listdir(os.path.join(root, 'images')))[:opt.limit or None]
                        for nm in names:
                            gts = [g for g in os.listdir(os.path.join(root, 'masks')) if os.path.splitext(g)[0] == os.path.splitext(nm)[0]]
                            if not gts:
                                continue
                            img, m = load(os.path.join(root, 'images', nm), os.path.join(root, 'masks', gts[0]))
                            row = score(predict, img, m, st + '/' + nm, s)
                            if row is None:
                                continue
                            row.update(arm=arm, seed=seed, strength=s, set=st, image=nm)
                            w.writerow(row)
                            n += 1
                    f.flush()
                    print('== {}_s{} strength {}: {} images'.format(arm, seed, s, n))
                del predict
                torch.cuda.empty_cache()


def _ci(v):
    from seed_summary import t_crit
    v = np.asarray(v, float)
    if len(v) < 2:
        return float(v.mean()), float('nan'), float('nan')
    h = t_crit(len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v))
    return float(v.mean()), float(v.mean() - h), float(v.mean() + h)


def summary(path):
    rows = list(csv.DictReader(open(path)))
    by = {}
    for r in rows:
        by.setdefault((r['arm'], float(r['strength'])), {}).setdefault(int(r['seed']), []).append(r)

    def per_seed(rs, sel=lambda r: True):
        out = {'d1': [], 'dec': [], 'ctl': [], 'diff': [], 'site': [], 'f95': []}
        for seed, xs in sorted(rs.items()):
            xs = [r for r in xs if sel(r)]
            st = [r for r in xs if r['has_site'] == '1']
            if not st:
                continue
            out['d1'].append(100 * np.mean([float(r['dice_ctrl']) - float(r['dice_flat']) for r in st]))
            dec = np.mean([int(r['new_hit_decoy']) for r in st])
            ctl = np.mean([int(r['new_hit_ctrl']) for r in st])
            out['dec'].append(100 * dec)
            out['ctl'].append(100 * ctl)
            out['diff'].append(100 * (dec - ctl))
            out['site'].append(100 * len(st) / max(len(xs), 1))
            out['f95'].append(np.median([float(r['factor95']) for r in xs]))
        return out

    fmt = lambda c: '{:+.2f} [{:+.2f}, {:+.2f}]'.format(*c)
    verdicts = {}
    for (arm, s), rs in sorted(by.items(), key=lambda k: (k[0][1], k[0][0])):
        o = per_seed(rs)
        if not o['d1']:
            continue
        d1, dec, ctl, diff = _ci(o['d1']), _ci(o['dec']), _ci(o['ctl']), _ci(o['diff'])
        print('\n{} strength {} ({} seeds, site found in {:.0f}% of images, median edit factor p95 {:.2f})'.format(
            arm, s, len(o['d1']), np.mean(o['site']), np.mean(o['f95'])))
        print('  D1 excess drop, control - flatten (Dice points)   {}'.format(fmt(d1)))
        print('  D2 new hits at the site: decoy {:.1f}%  control {:.1f}%  decoy - control {}'.format(dec[0], ctl[0], fmt(diff)))
        for lab, sel in (('bright polyps', lambda r: float(r['contrast'] or 'nan') >= LOW_CONTRAST),
                         ('low-contrast or dark', lambda r: float(r['contrast'] or 'nan') < LOW_CONTRAST)):
            q = per_seed(rs, sel)
            if q['d1']:
                print('     {:<22s} D1 {}   decoy hits {:.1f}%'.format(lab, fmt(_ci(q['d1'])), np.mean(q['dec'])))
        if s == 1.0 and arm.endswith('VANILLA'):
            p1 = d1[0] >= 3 and d1[1] > 0
            p2 = dec[0] >= 10 and dec[0] >= 3 * max(ctl[0], 1e-9) and diff[1] > 0
            v = {(True, True): 'PROMISING', (False, True): 'D2 only: false-positive problem, rethink',
                 (True, False): 'D1 only: brightness may be a valid cue, STOP',
                 (False, False): 'neither, STOP'}[(p1, p2)]
            verdicts[arm] = v
            print('  >> RULE ({}): D1 {}  D2 {}  ->  {}'.format(arm, 'met' if p1 else 'not met', 'met' if p2 else 'not met', v))
    # secondary: each trained arm minus vanilla, paired by seed, strength 1
    for net, (van, *others) in ARMS.items():
        for a in others:
            A, V = by.get((a, 1.0)), by.get((van, 1.0))
            if not A or not V:
                continue
            seeds = sorted(set(A) & set(V))
            oa, ov = per_seed({k: A[k] for k in seeds}), per_seed({k: V[k] for k in seeds})
            if len(oa['d1']) != len(ov['d1']):
                continue
            print('\n{} - {} (strength 1, {} seeds paired): D1 {}   decoy - control hits {}'.format(
                a, van, len(seeds), fmt(_ci(np.subtract(oa['d1'], ov['d1']))), fmt(_ci(np.subtract(oa['diff'], ov['diff'])))))
    print('\nGATE A: ' + ('GO (at least one network PROMISING)' if 'PROMISING' in verdicts.values() else 'STOP')
          + '  ' + '; '.join('{}: {}'.format(k, v) for k, v in verdicts.items()))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', nargs='+', default=None)
    ap.add_argument('--seeds', nargs='+', type=int, default=[1, 2, 3, 4, 5, 6])
    ap.add_argument('--strengths', nargs='+', type=float, default=[1.0, 2.0])
    ap.add_argument('--sets', nargs='+', default=SETS)
    ap.add_argument('--test_path', default='./dataset/TestDataset/')
    ap.add_argument('--pranetv2_root', default=None, help='default: hosts.py ROOTS (../PraNet-V2/binary_seg)')
    ap.add_argument('--limit', type=int, default=0, help='images per set (0 = all)')
    ap.add_argument('--out', default='gate_a.csv')
    ap.add_argument('--summary', default=None, help='print the rule outcome from a CSV and exit')
    opt = ap.parse_args()
    if opt.summary:
        summary(opt.summary)
    else:
        run(opt)

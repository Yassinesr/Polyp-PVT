"""Gate A (revised 7 Dec 2026, before any run): is the network's use of the polyp's brightness
bump a SHORTCUT, or a valid shape cue? Inference only, on existing checkpoints. The edits below are
a diagnosis applied to test images and scored against the unchanged masks; none is part of any
training method.

Why the revision: in the first version, flattening the polyp was compared with the same edit away
from the polyp, so any model that uses the polyp's shading at all would pass; and the decoy was
the polyp's own (polyp-shaped) bump, which a model may rightly read as a polyp outline. Here both
tests compare an edit with its SIGN-FLIPPED twin of equal size: a model merely sensitive to edits
reacts to both alike; a model that reads "bright = polyp" reacts to one sign only.

Context measured 7 Dec (training 1,288 polyps vs unseen sets): 92% of training polyps are brighter
than their surround, and 86-97% at every unseen set (ETIS 97%, ColonDB 90%, PolypGen C1-C6 86-95%).
The cue does not break at unseen hospitals, so a method that removes it can only gain on the
minority of dark or low-contrast polyps and on false positives. Hence D2 below is required.

Edits per test image at 352 x 352 (r = the polyp's equivalent radius). Each is one smooth
multiplicative field on R, G and B alike; masks, texture and colour are untouched.
  B        = blur(log L, r/3) - blur(log L, 2r), over tissue only     (the polyp-scale bump)
  W        = the polyp mask blurred with sigma r/3, max 1
  flatten     log L - s*W*B       remove the polyp's own bump
  exaggerate  log L + s*W*B       the same field with the opposite sign (equal size)
  At a background site (same size, >= 2r from the polyp, >= 95% tissue, brightness closest to the
  polyp's surround, 200 draws seeded by the image name), with G = a round disk of radius r blurred
  with sigma r/3 (max 1) and a = the polyp's mean bump |mean(W*B over the mask)|, at least 0.05:
  round_bright  log L + s*a*G     a featureless round bright bump (no polyp shape, texture, colour)
  round_dark    log L - s*a*G     the same field, darker (equal size)
  shaped        log L + s*W*B moved to the site   the polyp's own bump (the first version's decoy)

Scored per image (prediction = sigmoid > 0.5 at 352; mask resized with nearest):
  Dice on the polyp under orig, flatten, exaggerate.
  A site HIT = at least 25% of the site disk (radius r) predicted polyp; a NEW hit = a hit under
  the edit where the original image had none.
  Natural bumps (original image only): background components where B > the polyp's mean bump, of
  area >= 0.3 x the polyp, >= 2r from the polyp; FIRED = >= 25% predicted. Random spots: disks of
  radius r at tissue sites >= 2r from the polyp and from every natural bump; same test.

RULE (fixed before any run; strength s = 1 primary, s = 2 secondary; seeds 1-6; ETIS and ColonDB
pooled; per network; 95% t interval over the six seeds; judged on the VANILLA arm):
  D1 brightness-specific dependence, on polyps brighter than their surround:
       Dice(exaggerate) - Dice(flatten) >= 3 Dice points, interval above 0.
  D2 spurious bump response, on images with a site:
       new hits by round_bright in >= 10% of images, >= 3 x those of round_dark,
       and the interval of (round_bright - round_dark) new-hit rate above 0.
  Verdict per network:
    D1 and D2   PROMISING: go to Gate B (training) on that network.
    D2 only     a bare bright bump fools it, but polyps do not depend on brightness: a
                false-positive problem; decoys alone may help; rethink before Gate B.
    D1 only     brightness matters for polyps, but a bare bump does not fool it: a valid cue,
                not a shortcut. STOP.
    neither     STOP.
  Gate A says GO only if at least one network is PROMISING.

Reported whatever they show (no verdict): plain flips and FCT minus vanilla on D1 and D2 (prediction:
flips change neither); D1 and D2 split by polyp contrast; the shaped-decoy new-hit rate; the natural-
bump vs random-spot firing rates; the share of images with a site; edit sizes. Not tested: whether
a network could detect the edits themselves. PolypGen is not used (needs the owner's go-ahead).

Run on the server (about 1-2 GPU-hours for both networks and both strengths), one line each:
  python test_gate_a.py | tail -1
  python gate_a_shading_probe.py --out gate_a.csv
  python gate_a_shading_probe.py --summary gate_a.csv | tee gate_a_summary.txt
Quick look: python gate_a_shading_probe.py --arms PVT_VANILLA --seeds 1 --limit 20 --out gate_a_try.csv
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
HIT = 0.25           # share of a disk predicted polyp that counts as a hit
LOW_CONTRAST = 0.07  # polyp brighter than its surround by less than this (0-1 luminance): low
MIN_AMP = 0.05       # smallest decoy amplitude (log luminance)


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


def apply(img, field):
    return np.clip(img * np.exp(field)[..., None], 0, 1)


def make_edits(img, m, name, s=1.0):
    """img: H x W x 3 in [0,1]; m: H x W bool polyp mask. Returns a dict, or None without a polyp.

    keys: flatten, exaggerate (images); round_bright, round_dark, shaped (images, or None without a
    site); site (bool disk or None); bumps, spots (lists of bool masks in the original image);
    r, contrast, amp, factor95."""
    from scipy.ndimage import binary_dilation, center_of_mass, label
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
    mean_bump = float(bump[m].mean())
    amp = max(abs(mean_bump), MIN_AMP)
    out = {'r': r, 'contrast': contrast(L, m, t), 'amp': amp,
           'flatten': apply(img, -s * bump), 'exaggerate': apply(img, s * bump)}
    cy, cx = center_of_mass(m)
    far = ~binary_dilation(m, iterations=int(2 * r) + 1)
    # natural bright bumps in the background, and random spots away from them
    lab, n = label((B > max(mean_bump, MIN_AMP)) & t & far)
    bumps = [lab == k for k in range(1, n + 1) if (lab == k).sum() >= 0.3 * m.sum()]
    near_bump = binary_dilation(np.any(bumps, axis=0), iterations=int(r) + 1) if bumps else np.zeros_like(m)
    ring = binary_dilation(m, iterations=max(3, int(r / 2))) & ~m & t
    target = logL[ring].mean() if ring.any() else logL[t].mean()
    rng = np.random.default_rng(int(hashlib.md5(name.encode()).hexdigest()[:8], 16))
    H, Wd = m.shape
    R = int(math.ceil(1.5 * r))
    best, spots = None, []
    for _ in range(200 if (H > 2 * R and Wd > 2 * R) else 0):
        y, x = int(rng.integers(R, H - R)), int(rng.integers(R, Wd - R))
        d = disk(m.shape, y, x, 1.5 * r)
        if not far[d].all() or t[d].mean() < 0.95:
            continue
        inner = disk(m.shape, y, x, r)
        if len(spots) < 3 and not near_bump[inner].any():
            spots.append(inner)
        cost = abs(logL[inner].mean() - target)
        if best is None or cost < best[0]:
            best = (cost, y, x)
    out['bumps'], out['spots'] = bumps, spots
    fields = [bump]
    if best is None:
        out.update(round_bright=None, round_dark=None, shaped=None, site=None)
    else:
        site = disk(m.shape, best[1], best[2], r)
        G = _gauss(site.astype(np.float32), max(r / 3, 1.0))
        G = G / max(G.max(), 1e-6)
        moved = shift(bump, int(round(best[1] - cy)), int(round(best[2] - cx)))
        out.update(site=site, round_bright=apply(img, s * amp * G), round_dark=apply(img, -s * amp * G),
                   shaped=apply(img, s * moved))
        fields += [amp * G, moved]
    f = np.exp(s * np.abs(np.concatenate([a[np.abs(a) > 1e-3] for a in fields])))
    out['factor95'] = float(np.percentile(f, 95)) if f.size else 1.0
    return out


def dice(p, g):
    return float(2 * (p & g).sum() / (p.sum() + g.sum() + 1e-9))


def score(predict, img, m, name, s=1.0):
    """predict: callable taking a list of H x W x 3 images, returning a list of bool masks."""
    e = make_edits(img, m, name, s)
    if e is None:
        return None
    has = e['site'] is not None
    imgs = [img, e['flatten'], e['exaggerate']] + ([e['round_bright'], e['round_dark'], e['shaped']] if has else [])
    P = predict(imgs)
    hit = lambda p, region: float(p[region].mean()) >= HIT  # noqa: E731
    row = {'r': round(e['r'], 2), 'contrast': round(e['contrast'], 4), 'amp': round(e['amp'], 4),
           'factor95': round(e['factor95'], 3), 'has_site': int(has),
           'dice_orig': dice(P[0], m), 'dice_flat': dice(P[1], m), 'dice_exag': dice(P[2], m),
           'nat_bumps': len(e['bumps']), 'nat_fired': sum(hit(P[0], b) for b in e['bumps']),
           'rand_spots': len(e['spots']), 'rand_fired': sum(hit(P[0], q) for q in e['spots'])}
    if has:
        base = hit(P[0], e['site'])
        row.update({k: int(hit(P[i], e['site']) and not base)
                    for k, i in (('new_round_bright', 3), ('new_round_dark', 4), ('new_shaped', 5))})
    else:
        row.update(new_round_bright='', new_round_dark='', new_shaped='')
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


FIELDS = ['arm', 'seed', 'strength', 'set', 'image', 'r', 'contrast', 'amp', 'factor95', 'has_site',
          'dice_orig', 'dice_flat', 'dice_exag', 'new_round_bright', 'new_round_dark', 'new_shaped',
          'nat_bumps', 'nat_fired', 'rand_spots', 'rand_fired']


def run(opt):
    try:
        import scipy  # noqa: F401
    except ImportError:
        sys.exit('gate_a_shading_probe.py needs scipy: pip install scipy (inference only; training is unaffected)')
    import torch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from hosts import get_host
    from Test_maps import resolve_checkpoint
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    arms = opt.arms or ARMS['polyppvt'] + ARMS['pranetv2']
    done = set()
    if os.path.isfile(opt.out):
        with open(opt.out) as f:
            rd = csv.DictReader(f)
            if rd.fieldnames != FIELDS:
                sys.exit('{} was written by another version of this script: use a new --out'.format(opt.out))
            done = {(r['arm'], int(r['seed']), float(r['strength'])) for r in rd}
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


def _f(r, k):
    try:
        return float(r[k])
    except (TypeError, ValueError):
        return float('nan')


def per_seed(rs, sel=lambda r: True):
    """Per-seed statistics. D1 uses polyps brighter than their surround (contrast > 0)."""
    o = {k: [] for k in ('d1', 'rb', 'rd', 'diff', 'shaped', 'nat', 'rand', 'site', 'f95')}
    for seed, xs in sorted(rs.items()):
        xs = [r for r in xs if sel(r)]
        bright = [r for r in xs if _f(r, 'contrast') > 0]
        st = [r for r in xs if r['has_site'] == '1']
        if not xs:
            continue
        o['d1'].append(100 * np.mean([_f(r, 'dice_exag') - _f(r, 'dice_flat') for r in bright]) if bright else float('nan'))
        if st:
            rb = np.mean([int(r['new_round_bright']) for r in st])
            rdk = np.mean([int(r['new_round_dark']) for r in st])
            o['rb'].append(100 * rb)
            o['rd'].append(100 * rdk)
            o['diff'].append(100 * (rb - rdk))
            o['shaped'].append(100 * np.mean([int(r['new_shaped']) for r in st]))
        nb, nf = sum(int(r['nat_bumps']) for r in xs), sum(int(r['nat_fired']) for r in xs)
        sb, sf = sum(int(r['rand_spots']) for r in xs), sum(int(r['rand_fired']) for r in xs)
        o['nat'].append(100 * nf / nb if nb else float('nan'))
        o['rand'].append(100 * sf / sb if sb else float('nan'))
        o['site'].append(100 * len(st) / len(xs))
        o['f95'].append(np.median([_f(r, 'factor95') for r in xs]))
    return o


def summary(path):
    rows = list(csv.DictReader(open(path)))
    by = {}
    for r in rows:
        by.setdefault((r['arm'], float(r['strength'])), {}).setdefault(int(r['seed']), []).append(r)
    fmt = lambda c: '{:+.2f} [{:+.2f}, {:+.2f}]'.format(*c)  # noqa: E731
    verdicts = {}
    for (arm, s), rs in sorted(by.items(), key=lambda k: (k[0][1], k[0][0])):
        o = per_seed(rs)
        if not o['d1']:
            continue
        d1, rb, rd, diff = _ci(o['d1']), _ci(o['rb'] or [float('nan')]), _ci(o['rd'] or [float('nan')]), _ci(o['diff'] or [float('nan')])
        print('\n{} strength {:g} ({} seeds; site in {:.0f}% of images; median edit factor p95 {:.2f})'.format(
            arm, s, len(o['d1']), np.nanmean(o['site']), np.nanmean(o['f95'])))
        print('  D1 exaggerate - flatten, bright polyps (Dice points)   {}'.format(fmt(d1)))
        print('  D2 new site hits: round bright {:.1f}%  round dark {:.1f}%  bright - dark {}'.format(rb[0], rd[0], fmt(diff)))
        print('     shaped decoy (polyp\'s own bump) {:.1f}%  |  natural bright bumps fired {:.1f}%  vs random spots {:.1f}%'.format(
            np.nanmean(o['shaped']) if o['shaped'] else float('nan'), np.nanmean(o['nat']), np.nanmean(o['rand'])))
        for lab, sel in (('bright polyps (>= 0.07)', lambda r: _f(r, 'contrast') >= LOW_CONTRAST),
                         ('low-contrast or dark', lambda r: _f(r, 'contrast') < LOW_CONTRAST)):
            q = per_seed(rs, sel)
            if q['d1']:
                fl = [100 * np.mean([_f(r, 'dice_orig') - _f(r, 'dice_flat') for r in xs if sel(r)] or [float('nan')]) for xs in rs.values()]
                print('     {:<24s} D1 {}   flatten drop {:+.2f}   round-bright hits {:.1f}%'.format(
                    lab, fmt(_ci([x for x in q['d1'] if not math.isnan(x)] or [float('nan')])), np.nanmean(fl),
                    np.nanmean(q['rb']) if q['rb'] else float('nan')))
        if s == 1.0 and arm.endswith('VANILLA'):
            p1 = d1[0] >= 3 and d1[1] > 0
            p2 = rb[0] >= 10 and rb[0] >= 3 * max(rd[0], 1e-9) and diff[1] > 0
            v = {(True, True): 'PROMISING', (False, True): 'D2 only: false-positive problem, rethink before Gate B',
                 (True, False): 'D1 only: brightness is a valid cue here, not a shortcut. STOP',
                 (False, False): 'neither. STOP'}[(p1, p2)]
            verdicts[arm] = v
            print('  >> RULE ({}): D1 {}  D2 {}  ->  {}'.format(arm, 'met' if p1 else 'not met', 'met' if p2 else 'not met', v))
    for net, (van, *others) in ARMS.items():
        for a in others:
            A, V = by.get((a, 1.0)), by.get((van, 1.0))
            if not A or not V:
                continue
            seeds = sorted(set(A) & set(V))
            oa, ov = per_seed({k: A[k] for k in seeds}), per_seed({k: V[k] for k in seeds})
            if len(oa['d1']) != len(ov['d1']) or len(oa['diff']) != len(ov['diff']):
                continue
            print('\n{} - {} (strength 1, {} seeds paired): D1 {}   round bright - dark hits {}'.format(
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

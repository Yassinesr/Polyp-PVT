"""CPU check of gate_a_shading_probe.py on real test images and three stand-in predictors:
  shortcut   fires on any bright bump                       -> D1 and D2 met (PROMISING)
  blind      ignores brightness (returns the true mask)     -> neither (STOP)
  sensitive  loses the polyp whenever it is edited, either sign -> D1 not met (the case the first
             version of Gate A could not reject)
Usage: python test_gate_a.py   (CPU, about a minute)"""
import contextlib
import csv
import io
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gate_a_shading_probe as G  # noqa: E402

ok = True


def check(name, cond, info=''):
    global ok
    ok = ok and bool(cond)
    print('{}  {}  {}'.format('PASS' if cond else 'FAIL', name, info))


root = './dataset/TestDataset/ETIS-LaribPolypDB'
names = sorted(os.listdir(os.path.join(root, 'images')))[:40]
data = []
for nm in names:
    gt = [g for g in os.listdir(os.path.join(root, 'masks')) if os.path.splitext(g)[0] == os.path.splitext(nm)[0]][0]
    img, m = G.load(os.path.join(root, 'images', nm), os.path.join(root, 'masks', gt))
    data.append((nm, img, m))

EDITS = ('flatten', 'exaggerate', 'round_bright', 'round_dark', 'shaped')
ratio_err, sign_err, polyp_change, iso_err = [], [], [], []
cb, cf, ce, sb, sa, sites = [], [], [], [], [], 0
for nm, img, m in data:
    e = G.make_edits(img, m, nm)
    if e is None:
        continue
    unclipped = (img > 0.02).all(-1) & (img < 0.98).all(-1)
    for k in EDITS:
        if e.get(k) is None:
            continue
        px = unclipped & (e[k] < 0.999).all(-1) & (e[k] > 0.001).all(-1)
        rr = e[k][px] / img[px]
        ratio_err.append(float(np.abs(rr - rr.mean(-1, keepdims=True)).max()) if rr.size else 0.0)
    # flatten and exaggerate: the same field with opposite signs
    px = unclipped & (e['flatten'] < 0.999).all(-1) & (e['exaggerate'] < 0.999).all(-1) & (e['flatten'] > 0.001).all(-1)
    lf = np.log(e['flatten'][px][:, 1] / img[px][:, 1])
    le = np.log(e['exaggerate'][px][:, 1] / img[px][:, 1])
    sign_err.append(float(np.abs(lf + le).max()) if lf.size else 0.0)
    L, t = G.luminance(img), G.luminance(img) > 0.08
    cb.append(G.contrast(L, m, t))
    cf.append(G.contrast(G.luminance(e['flatten']), m, t))
    ce.append(G.contrast(G.luminance(e['exaggerate']), m, t))
    if e['site'] is not None:
        sites += 1
        polyp_change.append(max(float(np.abs(e[k][m] - img[m]).max()) for k in ('round_bright', 'round_dark')))
        sb.append(G.contrast(L, e['site'], t))
        sa.append(G.contrast(G.luminance(e['round_bright']), e['site'], t))
        # round decoy is isotropic: its log field at 8 points on a circle around the site centre agrees
        f = np.log(np.clip(e['round_bright'][..., 1], 1e-3, 1) / np.clip(img[..., 1], 1e-3, 1))
        ys, xs = np.nonzero(e['site'])
        cy, cx, rad = ys.mean(), xs.mean(), 0.6 * e['r']
        v = [f[int(round(cy + rad * np.sin(a))), int(round(cx + rad * np.cos(a)))] for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
        iso_err.append(float(np.ptp(v)))
    e2 = G.make_edits(img, m, nm)
    if e['site'] is not None:
        assert np.array_equal(e['site'], e2['site'])

c = np.array([cb, cf, ce], float)
okc = ~np.isnan(c).any(0)
check('edits are one field on all three channels', max(ratio_err) < 1e-4, 'max deviation %.1e' % max(ratio_err))
check('flatten and exaggerate are the same field with opposite signs', max(sign_err) < 1e-4, 'max %.1e' % max(sign_err))
check('flatten moves polyp contrast toward 0, exaggerate away from it',
      np.median(np.abs(c[1, okc])) < 0.6 * np.median(np.abs(c[0, okc])) < 0.6 * np.median(np.abs(c[2, okc])),
      'median |contrast| orig %.3f flatten %.3f exaggerate %.3f' % tuple(np.median(np.abs(c[:, okc]), 1)))
check('a site is found in some images', sites >= 10, '%d of %d' % (sites, len(data)))
check('site edits leave the polyp pixels unchanged', max(polyp_change) < 0.02, 'max change %.4f' % max(polyp_change))
check('round decoy is round (no polyp shape)', max(iso_err) < 0.02, 'max spread on a circle %.4f' % max(iso_err))
s0, s1 = np.array(sb), np.array(sa)
oks = ~np.isnan(s0) & ~np.isnan(s1)
check('round bright decoy makes the site brighter than its surround', np.median(s1[oks]) > np.median(s0[oks]) + 0.02,
      'median site contrast %+.3f -> %+.3f' % (np.median(s0[oks]), np.median(s1[oks])))


def bump_detector(imgs):
    out = []
    for i in imgs:
        L = G.luminance(i)
        t = L > 0.08
        b = G.tissue_blur(np.log(L + 0.01), t, 4) - G.tissue_blur(np.log(L + 0.01), t, 30)
        out.append((b > 0.10) & t)
    return out


def rows_for(make_pred):
    rows = []
    for nm, img, m in data:
        r = G.score(make_pred(img, m), img, m, nm)
        if r is not None:
            rows.append(r)
    return rows


short = rows_for(lambda img, m: bump_detector)
blind = rows_for(lambda img, m: (lambda imgs: [m.copy() for _ in imgs]))
sens = rows_for(lambda img, m: (lambda imgs: [m.copy() if np.abs(i[m] - img[m]).max() < 0.01 else np.zeros_like(m) for i in imgs]))


def d1(rows):
    b = [r for r in rows if r['contrast'] > 0]
    return 100 * np.mean([r['dice_exag'] - r['dice_flat'] for r in b])


def hits(rows, k):
    st = [r for r in rows if r['has_site']]
    return 100 * np.mean([r[k] for r in st])


check('shortcut stand-in: D1 > 0', d1(short) > 3, 'D1 %+.1f points' % d1(short))
check('shortcut stand-in: round bright hits >> round dark hits', hits(short, 'new_round_bright') > 10 and hits(short, 'new_round_dark') < hits(short, 'new_round_bright') / 3,
      'bright %.0f%%, dark %.0f%%' % (hits(short, 'new_round_bright'), hits(short, 'new_round_dark')))
check('blind stand-in: D1 = 0, no hits', d1(blind) == 0 and hits(blind, 'new_round_bright') == 0 and hits(blind, 'new_shaped') == 0)
check('edit-sensitive stand-in: flatten and exaggerate both destroy the polyp, so D1 = 0',
      d1(sens) == 0 and np.mean([r['dice_flat'] for r in sens]) < 0.05, 'D1 %+.1f, mean Dice after flatten %.2f' % (d1(sens), np.mean([r['dice_flat'] for r in sens])))
nb = sum(r['nat_bumps'] for r in short)
check('natural bumps and random spots are counted', nb > 0 and sum(r['rand_spots'] for r in short) > 0,
      'shortcut stand-in fires on %d/%d natural bumps, %d/%d random spots' % (sum(r['nat_fired'] for r in short), nb,
                                                                           sum(r['rand_fired'] for r in short), sum(r['rand_spots'] for r in short)))


def verdict(rows):
    with tempfile.NamedTemporaryFile('w', suffix='.csv', delete=False, newline='') as f:
        w = csv.DictWriter(f, G.FIELDS)
        w.writeheader()
        for seed in range(1, 7):
            for r in rows:
                w.writerow(dict(r, arm='PVT_VANILLA', seed=seed, strength=1.0, set='ETIS', image='x'))
        path = f.name
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        G.summary(path)
    os.unlink(path)
    return buf.getvalue().strip().splitlines()[-1]


v = [verdict(short), verdict(blind), verdict(sens)]
check('summary: shortcut -> GO, blind -> STOP, edit-sensitive -> STOP',
      v[0].startswith('GATE A: GO') and v[1].startswith('GATE A: STOP') and v[2].startswith('GATE A: STOP'), ' | '.join(v))

# the model path: a tiny network through model_predictor
import torch  # noqa: E402


class _Host:
    def build(self):
        torch.manual_seed(0)
        return torch.nn.Conv2d(3, 1, 3, padding=1)

    def heads(self, out):
        return out

    def logit(self, h):
        return h


net = _Host().build()
with tempfile.NamedTemporaryFile(suffix='.pth', delete=False) as f:
    torch.save(net.state_dict(), f.name)
    ck = f.name
pred = G.model_predictor(_Host(), ck, 'cpu')
img = data[0][1]
x = torch.from_numpy(((img - G.MEAN) / G.STD).transpose(2, 0, 1).copy()).float()[None]
ref = (torch.sigmoid(net(x))[0, 0] > 0.5).numpy()
out = pred([img, img])
os.unlink(ck)
check('model_predictor: same masks as a direct forward pass', len(out) == 2 and np.array_equal(out[0], ref) and out[0].shape == (G.SIZE, G.SIZE))

print('TEST_GATE_A', 'PASSED' if ok else 'FAILED')
sys.exit(0 if ok else 1)

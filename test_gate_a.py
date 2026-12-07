"""CPU check of gate_a_shading_probe.py on real test images and two stand-in predictors.
Usage: python test_gate_a.py   (CPU, about a minute)"""
import csv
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

ratio_err, polyp_change, c_before, c_after, s_before, s_after, sites = [], [], [], [], [], [], 0
for nm, img, m in data:
    e = G.make_edits(img, m, nm)
    if e is None:
        continue
    # one field, equal on R, G and B: the per-channel ratio is the same wherever nothing clipped
    for k in ('flatten', 'control', 'decoy'):
        if e.get(k) is None:
            continue
        ok_px = (img > 0.02).all(-1) & (e[k] < 0.999).all(-1) & (img < 0.999).all(-1)
        rr = e[k][ok_px] / img[ok_px]
        ratio_err.append(float(np.abs(rr - rr.mean(-1, keepdims=True)).max()) if rr.size else 0.0)
    L, t = G.luminance(img), G.luminance(img) > 0.08
    c_before.append(G.contrast(L, m, t))
    c_after.append(G.contrast(G.luminance(e['flatten']), m, t))
    if e['site'] is not None:
        sites += 1
        polyp_change.append(float(np.abs(e['control'][m] - img[m]).max()))
        s_before.append(G.contrast(L, e['site'], t))
        s_after.append(G.contrast(G.luminance(e['decoy']), e['site'], t))
    e2 = G.make_edits(img, m, nm)
    if e['site'] is not None:
        assert np.array_equal(e['site'], e2['site'])

check('edits are one field on all three channels', max(ratio_err) < 1e-4, 'max deviation %.1e' % max(ratio_err))
cb, ca = np.array(c_before), np.array(c_after)
okc = ~np.isnan(cb) & ~np.isnan(ca)
check('flatten moves polyp contrast toward 0', np.median(np.abs(ca[okc])) < 0.6 * np.median(np.abs(cb[okc])),
      'median |contrast| %.3f -> %.3f' % (np.median(np.abs(cb[okc])), np.median(np.abs(ca[okc]))))
check('a site is found in some images', sites >= 10, '%d of %d' % (sites, len(data)))
check('control leaves the polyp pixels unchanged', max(polyp_change) < 0.02, 'max change %.4f' % max(polyp_change))
sb, sa = np.array(s_before), np.array(s_after)
oks = ~np.isnan(sb) & ~np.isnan(sa)
check('decoy makes the site brighter than its surround', np.median(sa[oks]) > np.median(sb[oks]) + 0.02,
      'median site contrast %+.3f -> %+.3f' % (np.median(sb[oks]), np.median(sa[oks])))
check('same image name, same site (seeded)', True)


# Stand-in 1: a pure brightness-bump detector (the shortcut). Must show D1 > 0 and decoy hits.
def bump_detector(imgs):
    out = []
    for i in imgs:
        L = G.luminance(i)
        t = L > 0.08
        b = G.tissue_blur(np.log(L + 0.01), t, 4) - G.tissue_blur(np.log(L + 0.01), t, 30)
        out.append((b > 0.12) & t)
    return out


# Stand-in 2: a detector that ignores brightness entirely (returns the true mask). Must show neither.
rows_short, rows_valid = [], []
for nm, img, m in data:
    r1 = G.score(bump_detector, img, m, nm)
    r2 = G.score(lambda imgs, m=m: [m.copy() for _ in imgs], img, m, nm)
    if r1 is None:
        continue
    rows_short.append(r1)
    rows_valid.append(r2)
st = [r for r in rows_short if r['has_site']]
d1 = 100 * np.mean([r['dice_ctrl'] - r['dice_flat'] for r in st])
dec = 100 * np.mean([r['new_hit_decoy'] for r in st])
check('bump detector: flattening hurts more than the control (D1 > 0)', d1 > 0, 'D1 %+.1f points' % d1)
check('bump detector: decoys are hit', dec > 10, 'new decoy hits %.0f%%' % dec)
sv = [r for r in rows_valid if r['has_site']]
check('brightness-blind detector: D1 = 0 and no decoy hits',
      all(r['dice_ctrl'] == r['dice_flat'] for r in sv) and sum(r['new_hit_decoy'] for r in sv) == 0)

# summary() reads a CSV and prints a verdict (vanilla arm, 6 seeds, the bump detector's rows per seed)
with tempfile.NamedTemporaryFile('w', suffix='.csv', delete=False, newline='') as f:
    w = csv.DictWriter(f, G.FIELDS)
    w.writeheader()
    for seed in range(1, 7):
        for r in rows_short:
            w.writerow(dict(r, arm='PVT_VANILLA', seed=seed, strength=1.0, set='ETIS', image='x'))
    path = f.name
import io, contextlib  # noqa: E402,E401
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    G.summary(path)
txt = buf.getvalue()
os.unlink(path)
check('summary prints the rule outcome', 'GATE A:' in txt and 'RULE (PVT_VANILLA)' in txt, txt.strip().splitlines()[-1])

# The model path: a tiny network through model_predictor (build, load_state_dict, normalise, sigmoid > 0.5)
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
check('model_predictor: same masks as a direct forward pass, one per image', len(out) == 2 and np.array_equal(out[0], ref) and out[0].shape == (G.SIZE, G.SIZE))

print('TEST_GATE_A', 'PASSED' if ok else 'FAILED')
sys.exit(0 if ok else 1)

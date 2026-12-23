"""Exploratory lead for DEC-36: which part of the image shows its orientation, and does it follow the networks' preference?

1. A linear orientation classifier (upright against flipped) on 16 x 16 thumbnails of the training images, tested on the test
   sets: whole frame, background (polyp painted out), polyp (own box, mean colour removed, no position), dark frame.
2. The polyp's shading: slope of log brightness across the polyp, per SD of its height (+ = brighter below) or width (+ = right).
3. Networks' preference (Dice upright - flipped, evidence/tables/cause.tsv) against that slope.
"""
import os
from multiprocessing import Pool
import numpy as np, pandas as pd
from PIL import Image
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); R = os.path.join(H, 'dataset')
T, SETS = 'TrainDataset', ['Kvasir', 'CVC-ClinicDB', 'CVC-ColonDB', 'CVC-300', 'ETIS-LaribPolypDB']
st = lambda f: os.path.splitext(f)[0]


def load(j):
    im = Image.open(j[0]).convert('RGB'); mk = Image.open(j[1]).convert('L')
    a = np.asarray(im.resize((128, 128), Image.BILINEAR), float) / 255; m = np.asarray(mk.resize((128, 128))) > 127
    sm = lambda x, n: x.reshape(n, len(x) // n, n, len(x) // n, -1).mean((1, 3))
    bg, pol = a.copy(), np.zeros((8, 8, 3))
    if m.any():
        y, x = np.nonzero(m); s = slice(y.min(), y.max() + 1), slice(x.min(), x.max() + 1); bg[m] = a[~m].mean(0)
        c = np.asarray(Image.fromarray((a[s] * 255).astype('uint8')).resize((32, 32)), float) / 255
        k = np.asarray(Image.fromarray((m[s] * 255).astype('uint8')).resize((32, 32))) > 127
        if k.any(): c[~k] = c[k].mean(0)
        pol = sm(c - c.mean((0, 1)), 8)
    dark = sm((a.mean(2) < .08).astype(float)[..., None], 16)
    g = np.asarray(im.convert('L').resize((176, 176), Image.BILINEAR), float) / 255; m = np.asarray(mk.resize((176, 176))) > 127; sh = (np.nan, np.nan)
    if m.sum() >= 30:
        y, x = np.nonzero(m); z = lambda q: (q - q.mean()) / (q.std() + 1e-6)
        co = np.linalg.lstsq(np.c_[np.ones(len(y)), z(x), z(y)], np.log(g[m] + .05), rcond=None)[0]; sh = co[2], co[1]
    return sm(a, 16), sm(bg, 16), pol, dark, sh


if __name__ == '__main__':
    D = {}
    with Pool(4) as p:
        for s in [T] + SETS:
            b = os.path.join(R, s if s == T else 'TestDataset/' + s); I = {st(f): f for f in os.listdir(b + '/images') if f.endswith(('.png', '.jpg'))}
            n = [f for f in sorted(os.listdir(b + '/masks')) if f.endswith('.png') and st(f) in I]
            r = p.map(load, [(b + '/images/' + I[st(f)], b + '/masks/' + f) for f in n], chunksize=16)
            D[s] = [np.array([q[k] for q in r]) for k in range(4)], pd.DataFrame([q[4] for q in r], index=[(s, st(f)) for f in n], columns=['v', 'h'])
    print('1. ORIENTATION READ FROM ONE PART: share of images scored as upright (0.5 = no signal, below 0.5 = looks flipped)')
    for f, ax in (('v', 1), ('h', 2)):
        for k, nm in enumerate(('whole frame', 'background', 'polyp', 'dark frame')):
            A = lambda X: (X - np.flip(X, ax)).reshape(len(X), -1)
            tr = A(D[T][0][k]); sd = tr.std() + 1e-9
            w = LogisticRegression(C=.01, fit_intercept=False, max_iter=300).fit(np.r_[tr, -tr] / sd, np.r_[np.ones(len(tr)), np.zeros(len(tr))]).coef_[0]
            print('  %s %-12s' % (f, nm), ' '.join('%s %.2f' % (s, (A(D[s][0][k]) @ w > 0).mean()) for s in SETS))
    print('\n2. POLYP SHADING: mean slope, share of polyps brighter below / right')
    for s in [T] + SETS:
        q = D[s][1]; print('  %-18s' % s, ' '.join('%s %+.3f +- %.3f, %.2f' % (c, q[c].mean(), 1.96 * q[c].std() / q[c].count() ** .5, (q[c].dropna() > 0).mean()) for c in 'vh'))
    c = pd.read_csv(os.path.join(H, 'evidence/tables/cause.tsv'), sep='\t'); c['arm'] = c.checkpoint.str.replace(r'_s\d+$', '', regex=True)
    m = 100 * c.groupby(['arm', 'set', 'image'])[['dice_u', 'dice_h', 'dice_v']].mean(); Q = pd.concat([D[s][1] for s in SETS])
    print('\n3. PREFERENCE BY SHADING: Spearman over images (all; ranks within each set), mean preference by third of the slope')
    for f in 'vh':
        for a in m.index.unique('arm'):
            t = m.loc[a]; y = (t.dice_u - t['dice_' + f]); y.index = [(s, st(n)) for s, n in y.index]; q = Q[f].reindex(y.index); k = q.notna(); y, q = y[k], q[k]
            g = np.array([i[0] for i in y.index]); w = spearmanr(y.groupby(g).rank(pct=True), q.groupby(g).rank(pct=True)); r = spearmanr(y, q)
            print('  %s %-20s all %+.2f (p %.0e), within sets %+.2f (p %.0e)' % (f, a, *r, *w), y.groupby(pd.qcut(q, 3, labels=['above/left', 'flat', 'below/right']), observed=True).mean().round(1).to_dict())

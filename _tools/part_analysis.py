"""DEC-37: which property of the polyp carries the upside-down bias. Written before any row.  python _tools/part_analysis.py [part.tsv]"""
import os, sys
import numpy as np, pandas as pd
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'evidence', 'tables')
d = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else os.path.join(R, 'part.tsv'), sep='\t')
assert not d.duplicated(['checkpoint', 'set', 'image']).any()
d['arm'] = d.checkpoint.str.replace(r'_s\d+$', '', regex=True); print('seeds', d.groupby('arm').checkpoint.nunique().to_dict())
E = ['light', 'detail', 'rim', 'all3', 'polyp']; rng = np.random.default_rng(0)
m = d.groupby(['arm', 'set', 'image']).mean(numeric_only=True); V = [a for a in ('PVT_VANILLA', 'PRANETV2_VANILLA', 'ASGNET_VANILLA') if a in set(d.arm)]
res = {}
for a in m.index.unique('arm'):
    t = m.loc[a]; pr = lambda k: 100 * (t['d_' + k] - t['d_f_' + k]).values
    P = {e: (pr(e + '_h') - pr(e + '_v')) / 2 for e in E}; P['outline*'] = P['polyp'] - P['all3']
    n = len(t); B = rng.integers(0, n, (2000, n)); W = P['polyp']; w = W[B].mean(1)
    print('\n%s  preference %+.2f | after turning the whole polyp: upside-down %+.2f, left-right (control) %+.2f' % (a, 100 * (t.d_x - t.d_fx).mean(), pr('polyp_v').mean(), pr('polyp_h').mean()))
    for e, x in P.items():
        b = x[B].mean(1); q = np.percentile(b, [2.5, 97.5]); s = np.percentile(b / w, [2.5, 97.5]); res[a, e] = (*q, x.mean() / W.mean())
        print('  %-8s %+.2f [%+.2f, %+.2f]  share of the polyp part %.2f [%.2f, %.2f]' % (e, x.mean(), *q, x.mean() / W.mean(), *s))
if len(V) == 3:
    print('\nRULES (three vanilla networks; mirror = Polyp-PVT mirror-trained)')
    for e in ('light', 'detail', 'rim', 'outline*'):
        con = all(res[a, e][0] > 0 for a in V) and res.get(('PVT_VANILLA_MIRROR', e), (0, 0))[1] < 0
        print('  %-8s contributor: %s | main property (share >= 0.5 on all three): %s' % (e, con, con and all(res[a, e][2] >= .5 for a in V)))

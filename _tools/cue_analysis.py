"""DEC-36: is the polyp's shading the cue behind the flip bias? Rules in the decision record; written before any row.

Usage: python _tools/cue_analysis.py [cue.tsv]
"""
import os, sys
import numpy as np, pandas as pd
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'evidence', 'tables')
d = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else os.path.join(R, 'cue.tsv'), sep='\t')
K = ['set', 'image']; assert not d.duplicated(['checkpoint', 'flip'] + K).any()
d['arm'] = d.checkpoint.str.replace(r'_s\d+$', '', regex=True)
print('seeds per arm', d.groupby('arm').checkpoint.nunique().to_dict())
m = d.groupby(['arm', 'flip'] + K).mean(numeric_only=True)
rng = np.random.default_rng(0)


def ci(f, n, B=2000):
    v = [f(rng.integers(0, n, n)) for _ in range(B)]
    return '%+.2f [%+.2f, %+.2f]' % (f(np.arange(n)), *np.percentile(v, [2.5, 97.5]))


def parts(t):
    total = 100 * (t.d_x - t.d_fx).values
    shade = 50 * (t.d_x - t.d_Cx + t.d_fCx - t.d_fx).values
    polyp = 50 * (t.d_x - t.d_Ax + t.d_fAx - t.d_fx).values
    return total, shade, polyp, np.sign(t.ramp.values) * shade


for f, name in (('v', 'UPSIDE-DOWN'), ('h', 'LEFT-RIGHT')):
    print('\n%s FLIP (Dice points, 95%% over images)' % name)
    for a in m.index.unique('arm'):
        t = m.loc[(a, f)]; T, s, p, u = parts(t); n = len(t); far = np.abs(t.ramp.values) > np.median(np.abs(t.ramp.values))
        print('  %-20s preference %s' % (a, ci(lambda i: T[i].mean(), n)))
        print('      1. in the polyp %s, in the surroundings %s | polyp share %s' % (ci(lambda i: p[i].mean(), n), ci(lambda i: (T - p)[i].mean(), n), ci(lambda i: p[i].sum() / T[i].sum(), n)))
        print('      2. shading %s, share %s | %s minus %s %s; strong ramps only %s' % (ci(lambda i: s[i].mean(), n), ci(lambda i: s[i].sum() / T[i].sum(), n),
              *(('lit below', 'above') if f == 'v' else ('lit right', 'left')), ci(lambda i: u[i].mean(), n), ci(lambda i: u[far][i].mean(), int(far.sum()))))
if {'PVT_VANILLA_LITLOW', 'PVT_VANILLA_LITHIGH'} <= set(m.index.unique('arm')):
    print('\n3. TRAINING ON OPPOSITE LIGHT (real test images): preference for upright, LITLOW minus LITHIGH')
    for f in 'vh':
        a, b = (m.loc[(x, f)] for x in ('PVT_VANILLA_LITLOW', 'PVT_VANILLA_LITHIGH')); assert a.index.equals(b.index)
        x = parts(a)[0] - parts(b)[0]; print('  ', f, ci(lambda i: x[i].mean(), len(x)))

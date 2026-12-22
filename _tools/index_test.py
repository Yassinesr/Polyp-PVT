"""DEC-34: is the corrected orientation index a failure warning on PolypGen? Written before any row existed.

Usage: python _tools/index_test.py [vanilla.tsv fct.tsv]
"""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import rankdata
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'evidence', 'tables')
F = sys.argv[1:] or [os.path.join(R, f) for f in ('bias_probe_polypgen.tsv', 'bias_probe_polypgen_fct.tsv')]
d = pd.concat([pd.read_csv(f, sep='\t') for f in F], ignore_index=True)
d['arm'], d['seed'] = d.checkpoint.str[:-3], d.checkpoint.str[-1]
K = ['set', 'image']; V = ['PVT_VANILLA', 'PRANETV2_VANILLA', 'ASGNET_VANILLA']
PAIRS = [('PVT_VANILLA', 'S3FUP_L80'), ('PRANETV2_VANILLA', 'PRANETV2_S3FUP_L80')]
assert not d.duplicated(['checkpoint'] + K).any(), 'duplicate rows'
print('rows per checkpoint', d.groupby('checkpoint').size().to_dict(), '| images without a polyp', int((d.area == 0).sum()))
empty = d.mask_px == 0
d['corrected'] = d['index'].where(~empty, 1.0)        # finds nothing -> fully unstable
d['shift'] = d.mc_shift.where(~empty, 1.0)            # the same correction, for a fair comparison
d['unconf'] = 1 - d.conf                              # already 1 when empty
d['only_empty'] = empty.astype(float)
S = ['corrected', 'index', 'shift', 'unconf', 'only_empty']


def auc(f, x):
    n = f.sum(); r = rankdata(x)
    return (r[f].sum() - n * (n + 1) / 2) / (n * (len(f) - n))


rng = np.random.default_rng(0); ok = []
print('\nAUROC for Dice < 0.5, mean over seeds [95% interval, 500 resamples of images]')
for a in V + [f for _, f in PAIRS]:
    t = d[d.arm == a]; W = {c: t.pivot_table(index=K, columns='seed', values=c).values for c in S + ['dice']}
    n, m = W['dice'].shape; fail = W['dice'] < .5
    A = lambda ix: {c: np.mean([auc(fail[ix, s], W[c][ix, s]) for s in range(m)]) for c in S}
    p = A(np.arange(n)); B = pd.DataFrame([A(rng.integers(0, n, n)) for _ in range(500)]); q = B.quantile([.025, .975])
    print(a, 'images', n, 'seeds', m, 'failures', fail.sum(0).tolist(), 'empty', (W['only_empty'] > 0).sum(0).tolist())
    for c in S:
        print('   %-10s %.3f [%.3f, %.3f]' % (c, p[c], *q[c]), 'per seed', [round(auc(fail[:, s], W[c][:, s]), 3) for s in range(m)])
    for c in ('shift', 'unconf'):
        g = B.corrected - B[c]; print('   corrected - %-7s %+.3f [%+.3f, %+.3f]' % (c, p['corrected'] - p[c], *g.quantile([.025, .975])))
    if a in V: ok.append(p['corrected'] >= .75)
print('\nRULE: corrected index >= 0.75 on all three vanilla networks:', 'PASS' if len(ok) == 3 and all(ok) else 'FAIL')
print('\nFCT against vanilla, seeds paired')
for v, f in PAIRS:
    x = d[d.arm == v].set_index(['seed'] + K).sort_index(); y = d[d.arm == f].set_index(['seed'] + K).sort_index()
    if not len(y): continue
    assert x.index.equals(y.index); r = []
    for s in sorted(d.seed.unique()):                 # images picked on one vanilla seed, scored on the others
        b = (x.loc[s].dice < .5).values
        for k in set(d.seed) - {s}:
            g = 100 * (y.loc[k].dice - x.loc[k].dice).values; r.append((g[b].mean(), g[~b].mean()))
    print(v, 'index %.2f -> %.2f, corrected %.2f -> %.2f, Dice %+.2f; on vanilla failures %+.1f, rest %+.2f; empty masks %d -> %d' % (
        100 * x['index'].mean(), 100 * y['index'].mean(), 100 * x.corrected.mean(), 100 * y.corrected.mean(),
        100 * (y.dice - x.dice).mean(), *np.mean(r, 0), x.only_empty.sum(), y.only_empty.sum()))

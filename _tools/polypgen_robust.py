"""Post hoc, 1 Jan 2027: how far EXP-39 depends on one hospital, one seed or a few images. Index, equal-cost flips minus FCT."""
import os, numpy as np, pandas as pd
d = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'evidence', 'tables', 'polypgen_index.tsv'), sep='\t')
d['arm'], d['seed'], d['ix'] = d.checkpoint.str[:-3], d.checkpoint.str[-1].astype(int), 50 * (d.gap_h + d.gap_v)
def ci(z): h = 2.571 * z.std(ddof=1) / 6 ** .5; return '%+.2f [%+.2f, %+.2f] %d/6' % (z.mean(), z.mean() - h, z.mean() + h, (z > 0).sum())
rng = np.random.default_rng(0)
for F, A in (('S3FUP_L80', 'PVT_FLIP3X'), ('PRANETV2_S3FUP_L320', 'PRANETV2_FLIP3')):
    p = lambda a: d[d.arm == a].pivot_table(index=['set', 'image'], columns='seed', values='ix').sort_index()
    z = p(A) - p(F); assert z.shape == (1411, 6) and not z.isna().any().any(); c = z.index.get_level_values(0); print('==', A, 'minus', F)
    for s in sorted(set(c)): print('  %s n=%d  %s | index %.1f against %.1f' % (s[-2:], (c == s).sum(), ci(z[c == s].mean().values), p(A)[c == s].values.mean(), p(F)[c == s].values.mean()))
    print('  leave one hospital out: %s' % ', '.join('%s %+.2f' % (s[-2:], z[c != s].values.mean()) for s in sorted(set(c))))
    m = z.mean(axis=1).values; k = z.values
    b = [k[rng.integers(0, len(k), len(k))][:, rng.integers(0, 6, 6)].mean() for _ in range(4000)]; print('  resampling images and seeds together: %+.2f [%+.2f, %+.2f]' % (k.mean(), *np.percentile(b, [2.5, 97.5])))
    o = np.sort(m); print('  median image %+.2f | without the 5%% of images that favour FCT most: %+.2f | 5%% trimmed at both ends: %+.2f' % (np.median(m), o[:int(.95 * len(o))].mean(), o[int(.05 * len(o)):int(.95 * len(o))].mean()))

"""DEC-41: systematic bias, instability and preference left after each training, and eight orientations of PraNet-V2's FCT (lambda 32)."""
import os, numpy as np, pandas as pd
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'evidence', 'tables'); K = ['set', 'image']; r = lambda f: pd.read_csv(os.path.join(R, f), sep='\t')
P = pd.concat([r(f) for f in ('cause_pairs.tsv', 'cause_pairs_flips.tsv', 'cause_pairs_final.tsv')]); P = P[P.arm_a == P.arm_b].drop_duplicates(['arm_a', 'flip'] + K, keep='last')
D = pd.concat([r(f) for f in ('cause.tsv', 'cause_flips.tsv', 'cause_final.tsv')]).drop_duplicates(['checkpoint'] + K, keep='last'); D['a'] = D.checkpoint.str[:-3]
B = np.random.default_rng(0).integers(0, 798, (4000, 798)); q = lambda f: '%.2f [%.2f, %.2f]' % (f(np.arange(798)), *np.percentile([f(b) for b in B], [2.5, 97.5]))
S = lambda a: P[P.arm_a == a].groupby(K)[['cross', 'own']].mean().sort_index() * 100
for V, arms in (('PVT_VANILLA', ('PVT_FLIP1', 'PVT_FLIP3X', 'S3', 'S3FUP_L80')), ('PRANETV2_VANILLA', ('PRANETV2_FLIP1', 'PRANETV2_FLIP3', 'PRANETV2_S3', 'PRANETV2_S3FUP_L80', 'PRANETV2_S3FUP_L320'))):
    v = S(V); vc, vi = v.cross.values, (v.own - v.cross).values; print(V)
    C = S(arms[-1]); cc, ci = C.cross.values, (C.own - C.cross).values
    for a in arms:
        t = S(a); c, i = t.cross.values, (t.own - t.cross).values; p = D[D.a == a].groupby(K)[['dice_u', 'dice_v']].mean(); d = 100 * (p.dice_u - p.dice_v).values
        print('  %-20s bias left %s | instability left %s | prefers upright %s | bias minus FCT %s | instability minus FCT %s' % (a, q(lambda b: c[b].sum() / vc[b].sum()), q(lambda b: i[b].sum() / vi[b].sum()), q(lambda b: d[b].mean()), q(lambda b: (c - cc)[b].mean()), q(lambda b: (i - ci)[b].mean())))
o = pd.concat([r('orient_gap.tsv'), r('orient_gap_final.tsv')]).drop_duplicates(['checkpoint', 'transform'], keep='last'); o['a'] = o.checkpoint.str.replace(r'_s\d.*', '', regex=True); o['s'] = o.checkpoint.str.extract(r'_s(\d)')[0].astype(int)
w = o[(o.s <= 3) & o.a.isin(['PRANETV2_VANILLA', 'PRANETV2_S3FUP_L320'])].pivot_table(index='a', columns='transform', values='test_mean') * 100; print(w.round(1).to_string()); print((100 * (w.loc['PRANETV2_S3FUP_L320'] / w.loc['PRANETV2_VANILLA'] - 1)).round(0).to_dict())

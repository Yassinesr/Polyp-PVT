"""Post hoc: what FCT gives beyond plain flips. Official Dice per set (paired by seed), index on training images, and hard images."""
import os, re, numpy as np, pandas as pd
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); E = os.path.join(H, 'evidence'); K = ['set', 'image']; N = ['Kvasir', 'ClinicDB', 'ColonDB', 'CVC-300', 'ETIS', 'mean']
def rows(f, a):
    d = {}
    for l in open(os.path.join(E, 'runs', f)):
        m = re.match(re.escape(a) + r'_s(\d)\s+((?:0\.\d+\s*){6})$', l.strip())
        if m: d[int(m[1])] = [100 * float(x) for x in m[2].split()]
    return np.array([d[s] for s in range(1, 7)])
def t(x):
    h = 2.571 * x.std(ddof=1) / 6 ** .5; return '%+.2f [%+.2f, %+.2f] %d/6' % (x.mean(), x.mean() - h, x.mean() + h, (x > 0).sum())
v, f = rows('pvt_fct_paired.txt', 'PVT_VANILLA'), rows('pvt_fct_paired.txt', 'S3FUP_L80'); p = rows('pvt_flips_summary.txt', 'PVT_FLIP1')
print('1. Polyp-PVT, official Dice, paired by seed')
for i, n in enumerate(N): print('  %-9s plain flips - vanilla %s | FCT - vanilla %s | FCT - plain flips %s' % (n, t(p[:, i] - v[:, i]), t(f[:, i] - v[:, i]), t(f[:, i] - p[:, i])))
g = pd.read_csv(os.path.join(E, 'tables', 'flip_gap.tsv'), sep='\t'); g['a'] = g.checkpoint.str.replace(r'_s\d.*', '', regex=True)
print('\n2. Index on the TRAINING images (%)', (100 * g.groupby('a').train.mean()).round(1).reindex(['PVT_VANILLA', 'PVT_FLIP1', 'S3', 'S3FUP_L80', 'PRANETV2_VANILLA', 'PRANETV2_FLIP1', 'PRANETV2_FLIP3', 'PRANETV2_S3', 'PRANETV2_S3FUP_L80']).to_dict())
D = pd.concat([pd.read_csv(os.path.join(E, 'tables', x), sep='\t') for x in ('cause.tsv', 'cause_flips.tsv')]).drop_duplicates(['checkpoint'] + K, keep='last')
D['a'], D['s'] = D.checkpoint.str[:-3], D.checkpoint.str[-1].astype(int); D['ix'] = 50 * (D.gap_h + D.gap_v); D['d'] = 100 * D.dice_u
W = {k: {s: q.set_index(K)[['ix', 'd']].sort_index() for s, q in z.groupby('s')} for k, z in D.groupby('a')}
print('\n3. Hard images: the quarter with the highest vanilla index, picked on one seed, scored on the others. Mean of seeds')
for V, P, C in (('PVT_VANILLA', 'PVT_FLIP1', 'S3FUP_L80'), ('PRANETV2_VANILLA', 'PRANETV2_FLIP1', 'PRANETV2_S3FUP_L80')):
    R = {k: [] for k in ('hard', 'rest')}
    for k in range(1, 7):
        r = {'hard': [], 'rest': []}
        for s in range(1, 7):
            if s == k: continue
            q = W[V][s].ix.rank(pct=True) > .75
            for n, m in (('hard', q), ('rest', ~q)): r[n].append([W[a][k][c][m].mean() for a in (V, P, C) for c in ('ix', 'd')])
        for n in r: R[n].append(np.mean(r[n], 0))
    for n in R:
        z = np.array(R[n]); m = z.mean(0); print('  %-17s %s: index vanilla %.1f, plain %.1f, FCT %.1f | FCT - plain: index %s, Dice %s' % (V, n, m[0], m[2], m[4], t(z[:, 4] - z[:, 2]), t(z[:, 5] - z[:, 3])))

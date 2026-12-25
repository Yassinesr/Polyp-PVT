"""Post hoc on DEC-38: the seed-specific part (instability), plain flips and three views against FCT; index per seed, h and v."""
import os, numpy as np, pandas as pd
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'evidence', 'tables'); K = ['set', 'image']; rng = np.random.default_rng(0)
P = pd.concat([pd.read_csv(os.path.join(R, f), sep='\t') for f in ('cause_pairs.tsv', 'cause_pairs_flips.tsv')]); P = P[P.arm_a == P.arm_b].drop_duplicates(['arm_a', 'flip'] + K, keep='last')
D = pd.concat([pd.read_csv(os.path.join(R, f), sep='\t') for f in ('cause.tsv', 'cause_flips.tsv')]).drop_duplicates(['checkpoint'] + K, keep='last')
E = lambda a: (lambda q: 100 * (q.own - q.cross).sort_index().values)(P[P.arm_a == a].groupby(K)[['own', 'cross']].mean()); G = lambda a: P[(P.arm_a == a) & (P.flip == 'h')].set_index(K).seed_gap.sort_index().values * 100
B = rng.integers(0, 798, (4000, 798)); ci = lambda f: '%+.2f [%+.2f, %+.2f]' % (f(np.arange(798)), *np.percentile([f(b) for b in B], [2.5, 97.5]))
for v, fl, w, c in (('PVT_VANILLA', 'PVT_FLIP1', 'S3', 'S3FUP_L80'), ('PRANETV2_VANILLA', 'PRANETV2_FLIP1', 'PRANETV2_S3', 'PRANETV2_S3FUP_L80')):
    print(v)
    for n, a in (('plain flips', fl), ('three views', w)):
        x, y, u, z = E(a), E(c), G(a), G(c)
        print('  %-11s seed-specific change: FCT leaves %s of it, difference %s of the mask | upright masks of two seeds differ by %.1f%%, FCT %.1f%%, difference %s'
              % (n, ci(lambda i: y[i].sum() / x[i].sum()), ci(lambda i: (x - y)[i].mean()), u.mean(), z.mean(), ci(lambda i: (u - z)[i].mean())))
    print('  vanilla: two seeds differ by %.1f%%' % G(v).mean())
    for s in ('dice_u',):
        m = lambda a: np.array([100 * D[D.checkpoint == '%s_s%d' % (a, k)][s].mean() for k in range(1, 7)]); d = m(c) - m(fl); h = 2.571 * d.std(ddof=1) / 6 ** .5
        print('  probe Dice upright, all images, FCT - plain flips %+.2f [%+.2f, %+.2f] %d/6' % (d.mean(), d.mean() - h, d.mean() + h, (d > 0).sum()))

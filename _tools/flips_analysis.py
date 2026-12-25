"""DEC-38: do plain flips remove the systematic flip bias as well as FCT? Written before any plain-flips row.

Usage: python _tools/flips_analysis.py [cause_flips.tsv cause_pairs_flips.tsv]
Vanilla and Polyp-PVT's FCT come from evidence/tables/cause.tsv and cause_pairs.tsv (EXP-32).
"""
import os, sys
import numpy as np, pandas as pd
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'evidence', 'tables')
F = sys.argv[1:] or [os.path.join(R, f) for f in ('cause_flips.tsv', 'cause_pairs_flips.tsv')]
NET = {'Polyp-PVT': ('PVT_VANILLA', 'PVT_FLIP1', 'S3', 'S3FUP_L80'), 'PraNet-V2': ('PRANETV2_VANILLA', 'PRANETV2_FLIP1', 'PRANETV2_S3', 'PRANETV2_S3FUP_L80')}
LAB = ('vanilla', 'plain flips', 'three views', 'FCT'); K = ['set', 'image']; rng = np.random.default_rng(0)
rd = lambda f: pd.read_csv(f, sep='\t'); old, new = rd(os.path.join(R, 'cause.tsv')), rd(F[0]); po, pn = rd(os.path.join(R, 'cause_pairs.tsv')), rd(F[1])
arm = lambda d: d.checkpoint.str.replace(r'_s\d+$', '', regex=True)
old, new = old.assign(arm=arm(old)), new.assign(arm=arm(new)); self_ = lambda p: p[p.arm_a == p.arm_b]
D = pd.concat([old[~old.arm.isin(new.arm)], new]); P = pd.concat([self_(po)[~self_(po).arm_a.isin(self_(pn).arm_a)], self_(pn)])
assert not D.duplicated(['checkpoint'] + K).any(); n = 798; B = rng.integers(0, n, (4000, n)); T5 = 2.571


def ci(v, f='%+.2f'):
    return (f + ' [' + f + ', ' + f + ']') % (v[0], *np.percentile(v[1:], [2.5, 97.5]))


def boot(f):
    return np.array([f(np.arange(n))] + [f(b) for b in B])


def seeds(x):
    x = np.asarray(x); h = T5 * x.std(ddof=1) / len(x) ** .5
    return '%+.2f [%+.2f, %+.2f], %d/%d' % (x.mean(), x.mean() - h, x.mean() + h, (x > 0).sum(), len(x))


for net, arms in NET.items():
    if not set(arms[1:]) <= set(D.arm): continue
    print('\n=== %s' % net); key = None; C, G, U, E = {}, {}, {}, {}
    for a in arms:
        q = P[P.arm_a == a].groupby(K)[['cross', 'own']].mean().sort_index(); key = q.index if key is None else key; assert q.index.equals(key) and len(q) == n
        C[a], E[a] = 100 * q.cross.values, 100 * (q.own - q.cross).values
        t = D[D.arm == a]; assert t.checkpoint.nunique() == 6, (a, t.checkpoint.nunique())
        U[a] = 100 * t.assign(u=t.dice_u - t.dice_v).groupby(K).u.mean().reindex(key).values
        s = t.assign(seed=t.checkpoint.str[-1]).groupby('seed'); G[a] = pd.DataFrame({'gap': 50 * (s.gap_h.mean() + s.gap_v.mean()), 'pref': 100 * (s.dice_u.mean() - s.dice_v.mean())})
    v, f, w, c = arms
    for a, l in zip(arms, LAB):
        print('  %-12s systematic change %s of the mask | left of vanilla %s | seed-specific left %s | prefers upright over upside-down %s | index %.1f'
              % (l, ci(boot(lambda i: C[a][i].mean())), ci(boot(lambda i: C[a][i].sum() / C[v][i].sum())), ci(boot(lambda i: E[a][i].sum() / E[v][i].sum())), ci(boot(lambda i: U[a][i].mean())), G[a].gap.mean()))
    d, r = boot(lambda i: (C[f] - C[c])[i].mean()), boot(lambda i: C[c][i].sum() / C[f][i].sum()); lo, hi = np.percentile(d[1:], [2.5, 97.5]); rl, rh = np.percentile(r[1:], [2.5, 97.5])
    out = 'FCT removes CLEARLY MORE' if lo > 0 and r[0] <= .67 else 'FCT removes more, by a small margin' if lo > 0 else 'PLAIN FLIPS remove more' if hi < 0 else 'as well as each other' if rl > .8 and rh < 1.25 else 'not settled'
    print('  RULE: systematic change, plain flips - FCT %s; FCT / plain flips %s -> %s' % (ci(d), ci(r), out))
    print('  same, three views - FCT %s; FCT / three views %s' % (ci(boot(lambda i: (C[w] - C[c])[i].mean())), ci(boot(lambda i: C[c][i].sum() / C[w][i].sum()))))
    print('  preference, plain flips - FCT %s over images; %s over seeds' % (ci(boot(lambda i: (U[f] - U[c])[i].mean())), seeds(G[f].pref.values - G[c].pref.values)))
    print('  index, plain flips - FCT, seeds paired %s' % seeds(G[f].gap.values - G[c].gap.values))

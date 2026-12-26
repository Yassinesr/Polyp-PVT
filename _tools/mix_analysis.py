"""DEC-39: does the preference for upright follow the share of upside-down training images? Written before any mixed run.

  python _tools/mix_analysis.py [mix.tsv]
"""
import os, sys
import numpy as np, pandas as pd
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'evidence', 'tables')
d = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else os.path.join(R, 'mix.tsv'), sep='\t'); K = ['set', 'image']
assert not d.duplicated(['checkpoint', 'epoch'] + K).any()
d['arm'], d['seed'] = d.checkpoint.str.replace(r'_s\d+$', '', regex=True), d.checkpoint.str.extract(r'_s(\d+)$')[0].astype(int)
d['pref'], d['ix'], d['du'] = 100 * (d.dice_u - d.dice_v), 50 * (d.gap_h + d.gap_v), 100 * d.dice_u
T = {4: 2.776, 7: 2.365, 16: 2.120}; rng = np.random.default_rng(0); X = np.array([25., 50., 75.]); ok = {}
for V in ('PVT_VANILLA', 'PRANETV2_VANILLA'):
    A = {0: V, 25: V + '_MIX25', 50: V + '_MIX50', 75: V + '_MIX75', 100: V + '_MIRROR'}
    for ep in ('best', 'last'):
        q = d[(d.epoch == ep) & d.arm.isin(A.values())]
        P = {s: q[q.arm == a].pivot(index=K, columns='seed', values='pref').sort_index() for s, a in A.items() if (q.arm == a).any()}
        if not all(s in P for s in (25, 50, 75)): print(V, ep, 'mixed runs missing'); continue
        n = len(P[50]); assert all(len(p) == n and p.index.equals(P[50].index) and not p.isna().any().any() for p in P.values())
        B = rng.integers(0, n, (4000, n)); print('\n=== %s, %s epoch' % (V, ep)); M = {}
        for s, p in sorted(P.items()):
            x = p.mean(axis=1).values; M[s] = x.mean(); r = q[q.arm == A[s]]
            print('  %3d%% upside-down  preference for upright %+.2f [%+.2f, %+.2f]  seeds %s | index %.1f | Dice upright %.1f'
                  % (s, M[s], *np.percentile(x[B].mean(1), [2.5, 97.5]), ' '.join('%+.1f' % v for v in p.mean()), r.ix.mean(), r.du.mean()))
        c = (X - 50) / ((X - 50) ** 2).sum() * 50                                    # change in preference per 50 points of share
        Z = sum(w * P[int(s)].mean(axis=1).values for w, s in zip(c, X)); im = np.percentile(Z[B].mean(1), [2.5, 97.5])
        xs = np.concatenate([[s] * P[int(s)].shape[1] for s in X]); ys = np.concatenate([P[int(s)].mean().values for s in X])
        b, a0 = np.polyfit(xs, ys, 1); e = ys - (a0 + b * xs); df = len(xs) - 2; h = 50 * T[df] * (e @ e / df / ((xs - xs.mean()) ** 2).sum()) ** .5
        sd = (50 * b - h, 50 * b + h)
        order = M[25] > M[50] > M[75]; inside = (0 in M and 100 in M) and all(M[100] < M[s] < M[0] for s in (25, 50, 75))
        print('  from 25%% to 75%%: %+.2f points; 95%% over images [%+.2f, %+.2f], over runs [%+.2f, %+.2f] | ordered %s | between the two ends %s'
              % (Z.mean(), *im, *sd, order, inside if 100 in M and 0 in M else 'n/a'))
        if 0 in M and 100 in M: print('  distance from the straight line between the ends: ' + ', '.join('%d%% %+.2f' % (s, M[s] - (M[0] + (M[100] - M[0]) * s / 100)) for s in (25, 50, 75)))
        ok[V, ep] = dict(down=im[1] < 0 and sd[1] < 0, up=im[0] > 0 and sd[0] > 0, order=order, inside=inside)
print('\nRULES')
for V in ('PVT_VANILLA', 'PRANETV2_VANILLA'):
    if (V, 'best') not in ok or (V, 'last') not in ok: print(' ', V, 'incomplete'); continue
    b, l = ok[V, 'best'], ok[V, 'last']
    print('  %-17s' % V, 'CONTRADICTED' if b['up'] else 'DOSE RESPONSE' if b['down'] and b['order'] and b['inside'] and l['down'] else
          'FOLLOWS THE MIX, SHAPE NOT SETTLED' if b['down'] and l['down'] else 'BEST EPOCH ONLY, NOT CLAIMED' if b['down'] else 'NOT SHOWN')

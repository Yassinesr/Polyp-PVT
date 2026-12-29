"""DEC-40: can more flips replace consistency? Written before any of its runs.  python _tools/ceiling_analysis.py [ceiling.tsv ceiling_lambda.txt [ceiling2.tsv]]"""
import os, sys
import numpy as np, pandas as pd
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'evidence', 'tables')
F = sys.argv[1:] or [os.path.join(R, f) for f in ('ceiling.tsv', 'ceiling_lambda.txt', 'ceiling2.tsv')]
d = pd.concat([pd.read_csv(f, sep='\t') for f in [F[0]] + F[2:] if os.path.exists(f)]); tag = open(F[1]).read().split()[-1]
assert not d.duplicated(['checkpoint', 'epoch', 'set', 'image']).any()
d['ix'], d['dice'] = 50 * (d.gap_h + d.gap_v), 100 * d.dice_u
m = d.groupby(['checkpoint', 'epoch', 'set'])[['ix', 'dice']].mean().groupby(['checkpoint', 'epoch']).mean()       # five-set means
v = lambda a, e, k: np.array([m.loc[('%s_s%d' % (a, s), e), k] for s in range(1, 7)])
def diff(x, y):
    z = x - y; h = 2.571 * z.std(ddof=1) / 6 ** .5; return z.mean(), z.mean() - h, z.mean() + h, int((z > 0).sum())
have = set(d.checkpoint.str.replace(r'_s\d$', '', regex=True)); out = {}
for net, C, arms in (('Polyp-PVT', 'S3FUP_L80', ['PVT_FLIP1', 'S3', 'PVT_FLIP3X', 'PVT_FLIP6X']),
                     ('PraNet-V2', 'PRANETV2_S3FUP_' + tag, ['PRANETV2_FLIP1', 'PRANETV2_S3', 'PRANETV2_FLIP3', 'PRANETV2_FLIP6X', 'PRANETV2_S3FUP_L80'])):
    for e in ('best', 'last'):
        try: print('\n%s, %s epoch: FCT %s  index %.2f  Dice %.2f' % (net, e, C, v(C, e, 'ix').mean(), v(C, e, 'dice').mean()))
        except KeyError: print('\n%s, %s epoch: FCT rows missing' % (net, e)); continue
        for a in arms:
            if a not in have or a == C: continue
            try: x, y = v(a, e, 'ix'), v(a, e, 'dice')
            except KeyError: print('  %-22s no %s epoch' % (a, e)); continue
            i, q = diff(x, v(C, e, 'ix')), diff(v(C, e, 'dice'), y); out[a, e] = i, q
            print('  %-22s index %5.2f, above FCT by %+.2f [%+.2f, %+.2f] %d/6 | Dice %.2f, FCT ahead by %+.2f [%+.2f, %+.2f] %d/6' % (a, x.mean(), *i, y.mean(), *q))
def verdict(a, dice):
    if (a, 'best') not in out: return 'not run'
    (i, q), l = out[a, 'best'], out.get((a, 'last'))
    if i[1] > 0: return 'FLIPS STOP SHORT' + ('' if not l or l[0][0] > 0 else ', best epoch only') if not dice or q[0] >= -.5 else 'LOWER INDEX, BUT DICE LOST'
    return 'FLIPS BEAT FCT' if i[2] < 0 else 'NOT SHOWN'
print('\nRULES (chosen lambda on PraNet-V2: %s)' % tag)
print('  part 1, equal cost   Polyp-PVT: %s | PraNet-V2: %s' % (verdict('PVT_FLIP3X', 1), verdict('PRANETV2_FLIP3', 1)))
print('  part 2, six times    Polyp-PVT: %s | PraNet-V2: %s' % (verdict('PVT_FLIP6X', 1), verdict('PRANETV2_FLIP6X', 1)))
for n, a, b in (('Polyp-PVT', 'PVT_FLIP3X', 'PVT_FLIP6X'), ('PraNet-V2', 'PRANETV2_FLIP3', 'PRANETV2_FLIP6X')):
    if b in have: print('  from three to six times, %s: index falls by %+.2f [%+.2f, %+.2f] %d/6' % (n, *diff(v(a, 'best', 'ix'), v(b, 'best', 'ix'))))

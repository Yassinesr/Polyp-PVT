"""Post hoc: does agreement buy accuracy when the image is turned? Dice in the worst of the three orientations, and
polyps lost (Dice < 0.5) in at least one of them. Best epoch, evidence/tables/ceiling.tsv, paired by seed."""
import os, numpy as np, pandas as pd
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'evidence', 'tables', 'ceiling.tsv')
d = pd.read_csv(R, sep='\t'); d = d[d.epoch == 'best']; D = d[['dice_u', 'dice_h', 'dice_v']] * 100
d['up'], d['worst'], d['lost'], d['lost_up'], d['flip'] = D.dice_u, D.min(axis=1), 100. * (D.min(axis=1) < 50), 100. * (D.dice_u < 50), (D.dice_h + D.dice_v) / 2
d['some'] = 100. * ((D.min(axis=1) < 50) & (D.max(axis=1) >= 50))
m = d.groupby(['checkpoint', 'set'])[['up', 'flip', 'worst', 'lost_up', 'lost', 'some']].mean().groupby('checkpoint').mean()
g = lambda a: m.loc[['%s_s%d' % (a, s) for s in range(1, 7)]].values
print('five-set means: Dice upright | Dice flipped views | Dice worst view | lost upright % | lost in some view % | found in one view, lost in another %')
for C, A in (('S3FUP_L80', ('PVT_FLIP1', 'PVT_FLIP3X', 'S3')), ('PRANETV2_S3FUP_L320', ('PRANETV2_FLIP1', 'PRANETV2_FLIP3', 'PRANETV2_S3'))):
    print('%-20s' % C, g(C).mean(0).round(2))
    for a in A:
        z = g(C) - g(a); h = 2.571 * z.std(0, ddof=1) / 6 ** .5; print('%-20s' % a, g(a).mean(0).round(2)); print('   FCT minus it      ', ' | '.join('%+.2f [%+.2f, %+.2f]' % t for t in zip(z.mean(0), z.mean(0) - h, z.mean(0) + h)))

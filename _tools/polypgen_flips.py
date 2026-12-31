"""DEC-42: orientation index of flips and FCT on PolypGen, images pooled over the six centres, paired by seed (95% t interval, 6 seeds).

Two versions: the paper's index (Eq. 1), and the one of DEC-34 that counts an empty upright mask as 1.
  python _tools/polypgen_flips.py [ROWS.tsv]
"""
import os, sys
import numpy as np, pandas as pd
R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'evidence', 'tables', 'polypgen_index.tsv')
d = pd.read_csv(R, sep='\t'); d['arm'], d['seed'] = d.checkpoint.str[:-3], d.checkpoint.str[-1].astype(int)
d['index'] = 50 * (d.gap_h + d.gap_v)
d['empty1'] = np.where((d.dice_u < .05) & ((d.gap_h == 0) | (d.gap_v == 0)), 100., d['index'])      # a smoothed Dice near 0 and no change at all: nothing found
d['worst'] = 100 * d[['dice_u', 'dice_h', 'dice_v']].min(axis=1)
m = d.groupby(['arm', 'seed'])[['index', 'empty1', 'worst']].mean()
def ci(z): h = 2.571 * z.std(ddof=1) / 6 ** .5; return '%+.2f [%+.2f, %+.2f] %d/6' % (z.mean(), z.mean() - h, z.mean() + h, (z > 0).sum())
for F, arms in (('S3FUP_L80', ('PVT_VANILLA', 'PVT_FLIP1', 'PVT_FLIP3X', 'S3')), ('PRANETV2_S3FUP_L320', ('PRANETV2_VANILLA', 'PRANETV2_FLIP1', 'PRANETV2_FLIP3', 'PRANETV2_S3'))):
    f = m.loc[F]; assert len(f) == 6; print('%-20s index %.2f | empty = 1: %.2f | worst-view Dice %.2f' % (F, *f.mean()))
    img = d[d.arm == F].groupby(['set', 'image'])['index'].mean()
    for a in arms:
        x = m.loc[a]; assert len(x) == 6; o = d[d.arm == a].groupby(['set', 'image'])['index'].mean()
        print('  %-18s index %.2f, minus FCT %s | empty = 1: %.2f, minus FCT %s | FCT worst-view Dice ahead %s | FCT steadier on %.0f%% of images'
              % (a, x['index'].mean(), ci((x['index'] - f['index']).values), x.empty1.mean(), ci((x.empty1 - f.empty1).values), ci((f.worst - x.worst).values), 100 * (img < o - 1e-9).mean()))

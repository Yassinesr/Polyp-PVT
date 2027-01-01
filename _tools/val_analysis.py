"""DEC-45: orientation index and probe Dice at epochs picked on the validation images. Six seeds, paired, 95% t interval, five-set mean.
  python _tools/val_analysis.py [ROWS.tsv]"""
import os, sys
import pandas as pd
R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'evidence', 'tables', 'val_index.tsv')
d = pd.read_csv(R, sep='\t'); d['ix'] = 50 * (d.gap_h + d.gap_v); d['dice'] = 100 * d.dice_u; d['worst'] = 100 * d[['dice_u', 'dice_h', 'dice_v']].min(axis=1)
d['arm'], d['seed'] = d.checkpoint.str[:-3], d.checkpoint.str[-1]
m = d.groupby(['epoch', 'arm', 'seed', 'set'])[['ix', 'dice', 'worst']].mean().groupby(['epoch', 'arm', 'seed']).mean()
def ci(z): assert len(z) == 6; h = 2.571 * z.std() / 6 ** .5; return '%+.2f [%+.2f, %+.2f] %d/6' % (z.mean(), z.mean() - h, z.mean() + h, (z > 0).sum()), z.mean() - h > 0
F, N, X, PF, PX = 'S3FUP_L80_VAL', 'S3F_L80_VAL', 'PVT_FLIP3X_VAL', 'PRANETV2_S3FUP_L320_VAL', 'PRANETV2_FLIP3_VAL'
for e, t in (('best', 'EPOCH PICKED ON VALIDATION IMAGES (the rules)'), ('last', 'LAST EPOCH (for information)')):
    q = m.loc[e]; print(t); print((q.groupby('arm').mean().round(2)).to_string())
    for a, b, what, rule in ((X, F, 'flips 3x minus FCT, Polyp-PVT', 'R1'), (PX, PF, 'flips 3x minus FCT, PraNet-V2', 'R2'), (X, N, 'flips 3x minus FCT without Eq. 4', 'R3'), (N, F, 'FCT without Eq. 4 minus FCT', '')):
        s, up = ci(q.loc[a].ix - q.loc[b].ix); print('  index, %-34s %s%s' % (what, s, '   %s: %s' % (rule, 'MET' if up else 'NOT MET') if rule and e == 'best' else ''))
        print('      Dice, second minus first %s | worst view %s' % (ci(q.loc[b].dice - q.loc[a].dice)[0], ci(q.loc[b].worst - q.loc[a].worst)[0]))

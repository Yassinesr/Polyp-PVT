"""DEC-43: choose Polyp-PVT's lambda on the 162 validation images: the lowest mean index among the strengths whose Dice is
at most 0.5 points below the best strength's. Last epoch if all 30 runs kept it, else the best epoch; both are printed."""
import os, sys
import pandas as pd
R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'evidence', 'tables', 'lambda_pvt_val.tsv')
L = {'S3FUP': 0.5, 'S3FUP_L10': 1, 'S3FUP_L20': 2, 'S3FUP_L40': 4, 'S3FUP_L80': 8}
d = pd.read_csv(R, sep='\t'); d['lam'] = d.checkpoint.str[:-3].map(L); d['dice'], d['index'] = 100 * d.dice_u, 50 * (d.gap_h + d.gap_v)
n = d.groupby('epoch').checkpoint.nunique(); assert n['best'] == 30 and (d.groupby(['checkpoint', 'epoch']).size() == 162).all()
use = 'last' if n.get('last', 0) == 30 else 'best'
for e in sorted(n.index, key=lambda e: e != use):
    r = d[d.epoch == e].groupby(['lam', 'checkpoint'])[['dice', 'index']].mean(); m = r.groupby('lam').mean()
    print('%s epoch, %d runs%s' % (e, n[e], ' (the rule)' if e == use else ' (for information)'))
    for l, q in m.iterrows(): print('  lambda %-4g Dice %.2f  index %.2f  | index per run %s' % (l, q.dice, q['index'], ' '.join('%.2f' % x for x in r.loc[l]['index'])))
    ok = m[m.dice >= m.dice.max() - .5]; print('  -> lambda %g' % ok['index'].idxmin())

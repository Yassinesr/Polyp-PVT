"""DEC-43: choose Polyp-PVT's lambda on the 162 validation images: the lowest mean index among the strengths whose Dice is
at most 0.5 points below the best strength's. Seeds 1-3 of every strength, last epoch if every run kept it, else the best
epoch; both are printed. Reads lambda_pvt_val.tsv (0.5 to 8), lambda_pvt_val_16.tsv and lambda_pvt_val_32.tsv;
while one is missing the choice is printed as not final."""
import os, sys
import pandas as pd
T = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'evidence', 'tables')
F = sys.argv[1:] or [os.path.join(T, f) for f in ('lambda_pvt_val.tsv', 'lambda_pvt_val_16.tsv', 'lambda_pvt_val_32.tsv') if os.path.exists(os.path.join(T, f))]
L = {'S3FUP': 0.5, 'S3FUP_L10': 1, 'S3FUP_L20': 2, 'S3FUP_L40': 4, 'S3FUP_L80': 8, 'S3FUP_L160': 16, 'S3FUP_L320': 32}
d = pd.concat([pd.read_csv(f, sep='\t') for f in F]); d['lam'] = d.checkpoint.str[:-3].map(L); d['dice'], d['index'] = 100 * d.dice_u, 50 * (d.gap_h + d.gap_v)
d = d[d.checkpoint.str[-1].isin(list('123'))]
n = d.groupby('epoch').checkpoint.nunique(); N = 3 * d.lam.nunique(); assert n['best'] == N and (d.groupby(['checkpoint', 'epoch']).size() == 162).all(), n.to_dict()
use = 'last' if n.get('last', 0) == N else 'best'
if N < 21: print('NOT FINAL: strengths still missing:', sorted(set(L.values()) - set(d.lam)))
for e in sorted(n.index, key=lambda e: e != use):
    r = d[d.epoch == e].groupby(['lam', 'checkpoint'])[['dice', 'index']].mean(); m = r.groupby('lam').mean()
    print('%s epoch, %d runs%s' % (e, n[e], ' (the rule)' if e == use else ' (for information)'))
    for l, q in m.iterrows(): print('  lambda %-4g Dice %.2f  index %.2f  | index per run %s' % (l, q.dice, q['index'], ' '.join('%.2f' % x for x in r.loc[l]['index'])))
    ok = m[m.dice >= m.dice.max() - .5]; print('  -> lambda %g' % ok['index'].idxmin())

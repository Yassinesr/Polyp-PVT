"""DEC-35: what drives the flip bias. Rules are in the decision record; written before any row existed.

Usage: python _tools/cause_analysis.py [cause.tsv cause_pairs.tsv]
"""
import os, sys
import numpy as np, pandas as pd
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'evidence', 'tables')
F = sys.argv[1:] or [os.path.join(R, f) for f in ('cause.tsv', 'cause_pairs.tsv')]
d, p = (pd.read_csv(f, sep='\t') for f in F)
assert not d.duplicated(['checkpoint', 'set', 'image']).any()
d['arm'] = d.checkpoint.str.replace(r'_s\d+$', '', regex=True); K = ['set', 'image']
V = [a for a in ('PVT_VANILLA', 'PRANETV2_VANILLA', 'ASGNET_VANILLA') if a in set(d.arm)]
rng = np.random.default_rng(0)


def ci(f, n, B=2000):
    """f(index array) -> value; 95% interval over images."""
    v = [f(rng.integers(0, n, n)) for _ in range(B)]
    return '%+.3f [%+.3f, %+.3f]' % (f(np.arange(n)), *np.percentile(v, [2.5, 97.5]))


num = [c for c in d.columns if c not in K + ['checkpoint', 'arm']]
m = 100 * d.groupby(['arm'] + K)[num].mean()
print('MEANS (%), seeds per arm', d.groupby('arm').checkpoint.nunique().to_dict()); print(m.groupby('arm').mean().round(2).to_string())
print('\n1. PREFERENCE: Dice upright minus flipped (points; rule: interval above 0 and at least 0.5)')
for a in m.index.unique('arm'):
    t = m.loc[a]; print('  %-20s' % a, {f: ci(lambda ix, x=(t.dice_u - t['dice_' + f]).values: x[ix].mean(), len(t)) for f in 'hv'})
print('\n2. SYSTEMATIC SHARE: cross / own over seeds (rule: >= 0.5 systematic, <= 0.25 random)')
own = {}
for a in m.index.unique('arm'):
    for f in 'hv':
        t = p[(p.arm_a == a) & (p.arm_b == a) & (p.flip == f)]; own[a, f] = t
        print('  %-20s %s' % (a, f), ci(lambda ix, c=t.cross.values, o=t.own.values: c[ix].sum() / o[ix].sum(), len(t)),
              '| flip gap %.1f, seed-to-seed gap %.1f' % (m.loc[a]['gap_' + f].mean(), 100 * t.seed_gap.mean()))
print('\n3. WHERE: share of the flip gap that each part makes alone (rule: encoder >= 2/3 and decoder <= 1/3)')
for a in m.index.unique('arm'):
    t = m.loc[a]; g = (t.gap_h + t.gap_v).values
    print('  %-20s' % a, 'encoder', ci(lambda ix, e=(t.enc_h + t.enc_v).values: e[ix].sum() / g[ix].sum(), len(t)),
          'decoder', ci(lambda ix, e=(t.dec_h + t.dec_v).values: e[ix].sum() / g[ix].sum(), len(t)),
          '| stage alone', {s: round(2 * t['st%d' % s].sum() / g.sum(), 2) for s in (1, 2, 3, 4) if t['st%d' % s].notna().all()})
print('\n4. GRID AND SMALL MOVES: flip gap minus shift gap (points; rule: above 0 for every shift)')
for a in m.index.unique('arm'):
    t = m.loc[a]; print('  %-20s' % a, {s: ci(lambda ix, x=((t.gap_h + t.gap_v) / 2 - t[s]).values: x[ix].mean(), len(t)) for s in ('sh4', 'sh16', 'sh31')})
print('\n5-6. SAME CHANGE IN TWO ARMS? correlation of the systematic parts (1 same, 0 unrelated, -1 reversed)')
print('     mirror rule: >= +0.5 pretraining and architecture set the direction, <= -0.5 the polyp data; data share = (1 - r) / 2')
for (a, b), t in p[p.arm_a != p.arm_b].groupby(['arm_a', 'arm_b']):
    for f in 'hv':
        q = t[t.flip == f].set_index(K).cross; x, y = (own[z, f].set_index(K).cross.reindex(q.index).values for z in (a, b)); c = q.values
        print('  %-20s %-20s %s' % (a, b, f), ci(lambda ix: c[ix].sum() / np.sqrt(max(x[ix].sum(), 1e-9) * max(y[ix].sum(), 1e-9)), len(c)))

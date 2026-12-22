"""DEC-33 analyses on evidence/tables/bias_probe*.tsv (seed means per image unless stated)."""
import sys, os
import numpy as np, pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import roc_auc_score
import statsmodels.api as sm
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'evidence', 'tables')
d = pd.concat([pd.read_csv(os.path.join(R, f), sep='\t') for f in ('bias_probe.tsv', 'bias_probe_fct.tsv')])
d['arm'] = d.checkpoint.str.replace(r'_s\d$', '', regex=True); d['seed'] = d.checkpoint.str[-1]
assert not d.duplicated(['checkpoint', 'set', 'image']).any() and len(d) == 15 * 798
V = ['PVT_VANILLA', 'PRANETV2_VANILLA', 'ASGNET_VANILLA']
PAIRS = [('PVT_VANILLA', 'S3FUP_L80'), ('PRANETV2_VANILLA', 'PRANETV2_S3FUP_L80')]
K = ['set', 'image']; num = [c for c in d.columns if c not in K + ['checkpoint', 'arm', 'seed']]
m = d.groupby(['arm'] + K)[num].mean()                       # seed mean per image
print('0. MEANS PER ARM (all 798 images, and mean of the five set means)')
a = m.groupby('arm')[['dice', 'index', 'mc_h', 'mc_v', 'mc_r90', 'mc_shift']].mean()
s5 = m.groupby(['arm', 'set'])[['dice', 'index', 'mc_shift']].mean().groupby('arm').mean().add_suffix('_5set')
print(a.join(s5).mul(100).round(2).to_string())
print('\n1. FLIP vs 4-PIXEL SHIFT (paired Wilcoxon over images)')
for x in V + [p[1] for p in PAIRS]:
    t = m.loc[x]
    print(x, {c: (round(t[c].mean() / t.mc_shift.mean(), 2), round((t[c] > t.mc_shift).mean(), 2),
          '%.0e' % wilcoxon(t[c], t.mc_shift).pvalue) for c in ('mc_h', 'mc_v', 'mc_r90')}, '(ratio, share of images above, p)')
print('\n2. WHERE (pixel-weighted share of all changed pixels | mean over images)')
for x in V + [p[1] for p in PAIRS]:
    t = d[(d.arm == x) & (d.dis_px > 0)]
    print(x, {c: (round((t[c] * t.dis_px).sum() / t.dis_px.sum(), 3), round(t[c].mean(), 3)) for c in ('dis_band', 'dis_unsure', 'dis_fp', 'dis_fn')},
          'top 10%% of images hold %.0f%% of changed pixels' % (100 * t.dis_px.sort_values(ascending=False).head(len(t) // 10).sum() / t.dis_px.sum()))
print('\n3. SAME IMAGES ACROSS NETWORKS (Spearman of seed-mean index)')
w = m['index'].unstack('arm')
def partial(u, v, ctrl):
    r = lambda z: z.rank()
    X = sm.add_constant(pd.concat([r(c) for c in ctrl], axis=1))
    return np.corrcoef(sm.OLS(r(u), X).fit().resid, sm.OLS(r(v), X).fit().resid)[0, 1]
area = m.loc[V[0]].area
for i in range(3):
    for j in range(i + 1, 3):
        u, v = w[V[i]], w[V[j]]
        print(V[i], V[j], 'rho %.2f' % spearmanr(u, v)[0], '| given area %.2f' % partial(u, v, [area]),
              '| per set', {k: round(spearmanr(g[V[i]], g[V[j]])[0], 2) for k, g in w.groupby('set')})
for x in V:   # ceiling: agreement between seeds of the same network
    s = d[d.arm == x].pivot_table(index=K, columns='seed', values='index').corr('spearman').values
    print('  seed-to-seed', x, round(s[np.triu_indices(3, 1)].mean(), 2))
print('\n4. WHICH IMAGES (ranks, standardised OLS; set-clustered intercepts in B)')
z = lambda q: (q - q.mean()) / q.std()
P = ['area', 'off_centre', 'contrast', 'dark_border']
for x in V + ['POOLED']:
    t = (m.loc[V].groupby(K).mean() if x == 'POOLED' else m.loc[x]).dropna(subset=P).reset_index()
    X = pd.DataFrame({p: z(t[p].rank()) for p in P}); y = z(t['index'].rank())
    A = sm.OLS(y, sm.add_constant(X)).fit()
    B = sm.OLS(y, pd.concat([X, pd.get_dummies(t.set).astype(float)], axis=1)).fit()
    print(x, 'A', A.params[P].round(2).to_dict(), 'R2 %.2f' % A.rsquared, '| B', B.params[P].round(2).to_dict(), 'p', {p: '%.0e' % B.pvalues[p] for p in P})
print('\n5. RELIABILITY (per checkpoint, then mean over seeds)')
for x in V + [p[1] for p in PAIRS]:
    r = []
    for _, t in d[d.arm == x].groupby('seed'):
        f = t.dice < .5; k = t['index'].rank(ascending=False) <= len(t) * .1
        inner = [roc_auc_score(g.dice < .5, g['index']) for _, g in t.groupby('set') if (g.dice < .5).sum() >= 5]
        r.append((spearmanr(t['index'], t.dice)[0], roc_auc_score(f, t['index']), roc_auc_score(f, t.mc_shift), f.sum(), f[k].mean(), t.dice[~k].mean() - t.dice.mean(), np.mean(inner), (f & (t['index'] < .05)).sum()))
    print(x, dict(zip(['rho', 'AUROC', 'AUROC_shift', 'failures', 'fail_rate_top10%', 'dice_gain_dropping10%', 'AUROC_within_set', 'silent_failures(idx<5%)'], np.round(np.mean(r, 0), 3))), 'seed AUROCs', [round(q[1], 3) for q in r])
print('\n6. FCT vs VANILLA (seed-mean per image)')
for v, f in PAIRS:
    a, b = m.loc[v], m.loc[f]; di, dd = (b['index'] - a['index']), (b.dice - a.dice); bad = a.dice < .5
    print(v, 'index', '%.2f->%.2f' % (100 * a['index'].mean(), 100 * b['index'].mean()), 'lower on %.0f%% of images' % (100 * (di < 0).mean()),
          '| shift %.2f->%.2f' % (100 * a.mc_shift.mean(), 100 * b.mc_shift.mean()), '| Dice %+.2f' % (100 * dd.mean()),
          '| vanilla failures n=%d: index %+.1f Dice %+.1f; rest: index %+.1f Dice %+.2f' % (bad.sum(), 100 * di[bad].mean(), 100 * dd[bad].mean(), 100 * di[~bad].mean(), 100 * dd[~bad].mean()),
          '| rho(d index, d dice) %.2f' % spearmanr(di, dd)[0])
    q = pd.qcut(a['index'].rank(), 4, labels=['Q1 stable', 'Q2', 'Q3', 'Q4 unstable'])
    print('   by vanilla index quartile: Dice change', (100 * dd.groupby(q, observed=True).mean()).round(2).to_dict(), 'vanilla Dice', (100 * a.dice.groupby(q, observed=True).mean()).round(1).to_dict())
    g = d[d.arm.isin([v, f])].groupby(['arm', 'seed']).apply(lambda t: (t.dice < .5).sum(), include_groups=False); print('   failures per seed', g.unstack('seed').to_dict('index'))

# ---- post hoc checks (not in DEC-33) ----
D = d.set_index(['arm', 'seed'] + K).sort_index()
print('\nA. ONE SEED AGAINST ONE SEED: is agreement across networks as high as across seeds of one network?')
sp = lambda a, b, s, t: spearmanr(D.loc[(a, s)]['index'], D.loc[(b, t)]['index'].reindex(D.loc[(a, s)].index))[0]
for i in range(3):
    for j in range(i, 3):
        print(V[i], V[j], round(np.mean([sp(V[i], V[j], s, t) for s in '123' for t in '123' if i != j or s < t]), 2))
print('\nB. SILENT FAILURES: empty in every orientation (no changed pixel, Dice 0) gives index 0')
for c, t in d.groupby('checkpoint'):
    e = (t.dis_px == 0) & (t.dice < .01); f = t.dice < .5
    print(c, 'empty', e.sum(), 'failures', f.sum(), 'AUROC as registered %.3f' % roc_auc_score(f, t['index']),
          '| without the empties %.3f' % roc_auc_score(f[~e], t['index'][~e]), '| empties counted as index 1 %.3f' % roc_auc_score(f, t['index'].where(~e, 1)))
print('\nC. SELECTION-FREE VERSION OF 6: images picked on one vanilla seed, both arms scored on the other two')
for v, f in PAIRS:
    r, Q = [], []
    for s in '123':
        b = D.loc[(v, s)].dice < .5; q = pd.qcut(D.loc[(v, s)]['index'].rank(method='first'), 4, labels=False)
        for k in set('123') - {s}:
            x, y = D.loc[(v, k)], D.loc[(f, k)]; g = 100 * (y.dice - x.dice)
            r.append((g[b].mean(), 100 * (y['index'] - x['index'])[b].mean(), g[~b].mean())); Q.append(g.groupby(q).mean())
    print(v, 'failures: Dice %+.1f index %+.1f; rest: Dice %+.2f' % tuple(np.mean(r, 0)), '| Dice by index quartile, stable to unstable', np.mean(Q, 0).round(2))
print('\nD. HARD IMAGES, WITHOUT SHARED MASKS: index of row network (seed s) against Dice of column network (seed t != s)')
for a in V:
    print(a, {b: 'rho %.2f AUROC %.3f' % tuple(np.mean([(spearmanr(D.loc[(a, s)]['index'], D.loc[(b, t)].dice.reindex(D.loc[(a, s)].index))[0],
          roc_auc_score(D.loc[(b, t)].dice.reindex(D.loc[(a, s)].index) < .5, D.loc[(a, s)]['index'])) for s in '123' for t in '123' if s != t], 0)) for b in V})
print('images without a polyp:', int((d.area == 0).sum()), '| five-set index per seed-1-3 arm above in 0.')
print('typical image: median changed pixels', d[d.arm.isin(V)].groupby('arm').dis_px.median().to_dict(), 'of', 352 * 352)

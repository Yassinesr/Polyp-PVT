"""Main figure of the consistency story (Polyp-PVT): index against training cost, and against the consistency weight.

Six seeds, five-set mean of the best epoch. Rows: evidence/tables/flip_gap.tsv, ceiling.tsv (PVT_FLIP3X), lambda_pvt_test_16.tsv and _32.tsv (three seeds).
  python _tools/fig_ceiling.py OUT.pdf
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'evidence', 'tables'); SETS = ['CVC-300', 'CVC-ClinicDB', 'Kvasir', 'CVC-ColonDB', 'ETIS-LaribPolypDB']
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7, 'pdf.fonttype': 42, 'axes.linewidth': .6})
f = pd.read_csv(os.path.join(R, 'flip_gap.tsv'), sep='\t'); d = pd.read_csv(os.path.join(R, 'ceiling.tsv'), sep='\t')
d = d[d.epoch == 'best']; d['ix'] = 50 * (d.gap_h + d.gap_v); T = pd.concat([pd.read_csv(os.path.join(R, 'lambda_pvt_test_%d.tsv' % k), sep='\t') for k in (16, 32)]); T = T[T.epoch == 'best']; T['ix'] = 50 * (T.gap_h + T.gap_v)
c = pd.concat([d, T]).groupby(['checkpoint', 'set']).ix.mean().groupby('checkpoint').mean()
def ix(a):
    if a == 'PVT_FLIP3X': v = c[[f'{a}_s{s}' for s in range(1, 7)]].values
    elif a in ('S3FUP_L160', 'S3FUP_L320'): return c[[f'{a}_s{s}' for s in range(1, 4)]].values      # three seeds (DEC-43)
    else: v = 100 * f[f.checkpoint.str.match(a + r'_s[1-6](/PolypPVT)?$')][SETS].mean(axis=1).values
    assert len(v) == 6, (a, len(v)); return v
GREY, OR, GR, BL = '#7A7A7A', '#D9822B', '#3A9E5F', '#2F6DB5'
fig, ax = plt.subplots(1, 2, figsize=(4.8, 1.95), sharey=True)
def dots(a, x, v, col): a.plot(x + np.linspace(-.07, .07, len(v)) * (1 if a is ax[0] else 2), v, 'o', ms=1.8, color=col, alpha=.45, mec='none', zorder=2)
a = ax[0]
for n, arms, col, dy in (('no flips', ('PVT_VANILLA', 'PVT_VANILLA_3X'), GREY, .75), ('flips', ('PVT_FLIP1', 'PVT_FLIP3X'), OR, .75)):
    v = [ix(k) for k in arms]; a.plot([1, 3], [q.mean() for q in v], '-o', color=col, lw=1.4, ms=4, zorder=3)
    for x, q in zip((1, 3), v): dots(a, x, q, col)
    a.text(2, np.mean([q.mean() for q in v]) + dy, n, color=col, ha='center', fontsize=7, fontweight='bold')
v = ix('S3FUP_L80'); a.plot(3.3, v.mean(), 'D', color=BL, ms=5.5, zorder=4); dots(a, 3.3, v, BL); a.text(3.2, v.mean() - 1.15, 'FCT', color=BL, ha='right', va='center', fontsize=7.5, fontweight='bold')
a.set_xlim(.7, 3.65); a.set_xticks([1, 2, 3]); a.set_xticklabels(['1×', '2×', '3×']); a.set_xlabel('Training cost'); a.set_ylabel('Orientation index (%)\nlower is better'); a.set_title('Training longer does not help', fontsize=7.5, pad=3)
a = ax[1]; lam = [('0', 'S3'), ('0.5', 'S3FUP'), ('1', 'S3FUP_L10'), ('2', 'S3FUP_L20'), ('4', 'S3FUP_L40'), ('8', 'S3FUP_L80'), ('16', 'S3FUP_L160'), ('32', 'S3FUP_L320')]; v = [ix(k) for _, k in lam]
a.axhline(ix('PVT_FLIP3X').mean(), color=OR, lw=1, ls=(0, (4, 2)), zorder=1); a.text(7.35, ix('PVT_FLIP3X').mean() + .3, 'flips, 3× training', color=OR, ha='right', va='bottom', fontsize=6.5)
a.plot(range(8), [q.mean() for q in v], '-', color=BL, lw=1.4, zorder=3); a.plot(0, v[0].mean(), 'o', color=GR, ms=4.5, zorder=4); a.plot([1, 2, 3, 4, 6, 7], [v[i].mean() for i in (1, 2, 3, 4, 6, 7)], 'o', color=BL, ms=4, zorder=4); a.plot(5, v[5].mean(), 'D', color=BL, ms=5.5, zorder=4)
for x, q in enumerate(v): dots(a, x, q, GR if x == 0 else BL)
a.text(-.1, 5.55, 'three views,\nnever compared', color=GR, ha='left', va='center', fontsize=6.3); a.text(5, 4.85, 'FCT', color=BL, ha='center', fontsize=7.5, fontweight='bold')
a.set_xticks(range(8)); a.set_xticklabels([n for n, _ in lam]); a.set_xlabel('How strongly the views must agree (λ)'); a.set_title('Making the views agree does', fontsize=7.5, pad=3); a.set_xlim(-.45, 7.5)
for a in ax:
    a.set_ylim(4.4, 14); a.set_yticks([6, 8, 10, 12]); a.tick_params(length=2, width=.6, pad=2); a.grid(axis='y', color='#E6E6E6', lw=.5, zorder=0); a.set_axisbelow(True)
    for k in ('top', 'right'): a.spines[k].set_visible(False)
fig.subplots_adjust(left=.115, right=.995, top=.9, bottom=.19, wspace=.06); fig.savefig(sys.argv[1]); fig.savefig(sys.argv[1].replace('.pdf', '.png'), dpi=250)
print({n: round(ix(n).mean(), 2) for n in ('PVT_VANILLA', 'PVT_VANILLA_3X', 'PVT_FLIP1', 'PVT_FLIP3X', 'S3', 'S3FUP', 'S3FUP_L10', 'S3FUP_L20', 'S3FUP_L40', 'S3FUP_L80', 'S3FUP_L160', 'S3FUP_L320')})

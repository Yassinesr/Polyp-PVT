"""The dose-response figure of Sect. 3 (DEC-39): preference for upright against the share of upside-down training images.

Best epoch, evidence/tables/mix.tsv. Dots: one training run each. Bars: 95% over images, as in _tools/mix_analysis.py.
  python _tools/fig_dose.py OUT.pdf
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'evidence', 'tables', 'mix.tsv')
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7, 'pdf.fonttype': 42, 'axes.linewidth': .6})
d = pd.read_csv(R, sep='\t'); d = d[d.epoch == 'best']; d['p'] = 100 * (d.dice_u - d.dice_v)
d['arm'], d['seed'] = d.checkpoint.str.replace(r'_s\d+$', '', regex=True), d.checkpoint.str[-1]
B = np.random.default_rng(0).integers(0, 798, (4000, 798)); BLUE, GREY = '#2F6DB5', '#9A9A9A'
fig, ax = plt.subplots(1, 2, figsize=(4.8, 1.75), sharey=True)
for a, (V, t) in zip(ax, (('PVT_VANILLA', 'Polyp-PVT'), ('PRANETV2_VANILLA', 'PraNet-V2'))):
    xs, m, lo, hi = [0, 25, 50, 75, 100], [], [], []
    for x, s in zip(xs, ('', '_MIX25', '_MIX50', '_MIX75', '_MIRROR')):
        q = d[d.arm == V + s].pivot(index=['set', 'image'], columns='seed', values='p'); v = q.mean(axis=1).values
        a.plot(x + np.linspace(-3, 3, q.shape[1]), q.mean().values, 'o', ms=2.2, color=GREY, mec='none', zorder=2)
        m.append(v.mean()); l, h = np.percentile(v[B].mean(1), [2.5, 97.5]); lo.append(v.mean() - l); hi.append(h - v.mean())
    a.axhspan(0, 6, color='#F6EBDD', lw=0, zorder=0); a.axhspan(-6, 0, color='#E4ECF6', lw=0, zorder=0); a.axhline(0, color='k', lw=.6, zorder=1)
    a.errorbar(xs, m, yerr=[lo, hi], color=BLUE, lw=1.4, marker='o', ms=4, capsize=2, elinewidth=.9, zorder=3)
    a.set_title(t, fontsize=7.5, pad=3); a.set_xticks(xs); a.set_xticklabels(['0%', '25%', '50%', '75%', '100%']); a.set_ylim(-4.6, 5.4); a.set_yticks([-4, -2, 0, 2, 4])
    a.set_yticklabels(['4', '2', '0', '2', '4']); a.tick_params(length=2, width=.6, pad=2); a.set_xlim(-8, 108)
    for k in ('top', 'right'): a.spines[k].set_visible(False)
    a.text(106, 4.6, 'better upright', ha='right', va='center', color='#8A5A1E', fontsize=6.5); a.text(-6, -4.0, 'better upside-down', ha='left', va='center', color='#2A4F80', fontsize=6.5)
ax[0].set_ylabel('Dice gap (points)'); fig.supxlabel('Training images turned upside-down', fontsize=7, y=.03)
fig.subplots_adjust(left=.085, right=.995, top=.89, bottom=.23, wspace=.06); fig.savefig(sys.argv[1]); fig.savefig(sys.argv[1].replace('.pdf', '.png'), dpi=250)

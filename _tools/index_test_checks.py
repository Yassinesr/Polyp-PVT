"""Post hoc checks on the DEC-34 result: the image with no polyp pixels, and AUROC within each centre."""
import os, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as A
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'evidence', 'tables')
d = pd.concat([pd.read_csv(os.path.join(R, f), sep='\t') for f in ('bias_probe_polypgen.tsv', 'bias_probe_polypgen_fct.tsv')])
d['arm'] = d.checkpoint.str[:-3]; d['cor'] = d['index'].where(d.mask_px > 0, 1.0); d['unc'] = 1 - d.conf; d['fail'] = d.dice < .5
z = d[d.area == 0]; print('no polyp pixel at 352 px:', z[['set', 'image']].drop_duplicates().values.tolist(), 'off_centre', z.off_centre.unique())
e = d[d.area > 0]
for a, t in e.groupby('arm'):
    au = lambda q, c: np.mean([A(g.fail, g[c]) for _, g in q.groupby('checkpoint')])
    print('%-20s without it %.3f |' % (a, au(t, 'cor')), 'by centre', {c[-2:]: (round(float(au(q, 'cor')), 2), int(q.fail.sum() / 3)) for c, q in t.groupby('set')},
          '| of the 10%% highest-index masks %.0f%% failed, overall %.0f%%' % (100 * np.mean([g.nlargest(141, 'cor').fail.mean() for _, g in t.groupby('checkpoint')]), 100 * t.fail.mean()))
m = d.groupby(['arm', 'set', 'image'])['index'].mean().unstack('arm')
for v, f in (('PVT_VANILLA', 'S3FUP_L80'), ('PRANETV2_VANILLA', 'PRANETV2_S3FUP_L80')): print(v, 'FCT lowers the index on %.0f%% of images' % (100 * (m[f] < m[v]).mean()))

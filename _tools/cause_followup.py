"""Post hoc on the DEC-35 rows (exploratory): how much systematic change is left, and which data asymmetry it follows.

pull = Dice upright - Dice flipped, per image (seed mean). If a network learned "polyps are low" (or "the image is
bright below"), pull rises with how low the polyp is (how bright the lower half is) and reverses after mirror training.
"""
import os, sys
from multiprocessing import Pool
import numpy as np, pandas as pd, statsmodels.api as sm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_orientation import one, R as DATA
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'evidence', 'tables')
d, p = (pd.read_csv(os.path.join(R, f), sep='\t') for f in ('cause.tsv', 'cause_pairs.tsv'))
d['arm'] = d.checkpoint.str.replace(r'_s\d+$', '', regex=True); K = ['set', 'image']
rng = np.random.default_rng(0)


def job(k):
    b = os.path.join(DATA, 'TestDataset', k[0]); s = os.path.splitext(k[1])[0]
    i = next(os.path.join(b, 'images', s + e) for e in ('.png', '.jpg') if os.path.isfile(os.path.join(b, 'images', s + e)))
    return one((i, os.path.join(b, 'masks', s + '.png')))


if __name__ == '__main__':
    print('SYSTEMATIC CHANGE left, as % of the mask (mean cross), and vanilla Polyp-PVT to FCT')
    s = 100 * p[p.arm_a == p.arm_b].groupby(['arm_a', 'flip']).cross.mean().unstack(); print(s.round(2).to_string())
    print('  FCT / vanilla', (s.loc['S3FUP_L80'] / s.loc['PVT_VANILLA']).round(2).to_dict())
    m = 100 * d.groupby(['arm'] + K)[['dice_u', 'dice_h', 'dice_v']].mean()
    keys = list(m.loc['PVT_VANILLA'].index)
    with Pool(4) as q:
        X = pd.DataFrame(q.map(job, keys, chunksize=16), index=pd.MultiIndex.from_tuples(keys, names=K), columns=['px', 'py', 'bx', 'by'])
    print('\nPULL against position and brightness: standardised, points per SD, set intercepts, 95% interval (HC3)')
    Z = (X - X.mean()) / X.std(); sets = pd.get_dummies(X.index.get_level_values(0)).astype(float).set_index(X.index)
    for a in m.index.unique('arm'):
        for f, pos, br in (('v', 'py', 'by'), ('h', 'px', 'bx')):
            y = m.loc[a].dice_u - m.loc[a]['dice_' + f]
            o = sm.OLS(y, pd.concat([Z[[pos, br]], sets], axis=1)).fit(cov_type='HC3'); c = o.conf_int()
            edge = y.groupby(pd.cut(X[pos], [-1, -.1, .1, 1], labels=['high/left', 'middle', 'low/right']), observed=True).agg(['mean', 'size'])
            print('  %-20s %s' % (a, f), {n: '%+.2f [%+.2f, %+.2f]' % (o.params[k], *c.loc[k]) for n, k in (('position', pos), ('brightness', br))},
                  '| pull by polyp place', {k: '%+.1f (n=%d)' % (r['mean'], r['size']) for k, r in edge.iterrows()})
    print('\nPREFERENCE per set (Dice upright - upside-down)')
    print(m.assign(v=m.dice_u - m.dice_v).v.groupby(['arm', 'set']).mean().unstack().round(1).to_string())
    print('\nWHAT FCT REMOVES on Polyp-PVT (95% over images)')
    own = p[p.arm_a == p.arm_b].set_index(['arm_a', 'flip'] + K)
    B = [rng.integers(0, len(keys), len(keys)) for _ in range(2000)]
    def ci(f): return '%+.2f [%+.2f, %+.2f]' % (f(np.arange(len(keys))), *np.percentile([f(b) for b in B], [2.5, 97.5]))
    for f in 'hv':
        a, b = (own.loc[(z, f)].reindex(pd.MultiIndex.from_tuples(keys)) for z in ('PVT_VANILLA', 'S3FUP_L80'))
        ac, bc, ar, br = a.cross.values, b.cross.values, (a.own - a.cross).values, (b.own - b.cross).values
        g = (m.loc['PVT_VANILLA'].dice_u - m.loc['PVT_VANILLA']['dice_' + f] - m.loc['S3FUP_L80'].dice_u + m.loc['S3FUP_L80']['dice_' + f]).values
        print(' ', f, 'systematic change left', ci(lambda i: bc[i].sum() / ac[i].sum()), '| seed-specific change left', ci(lambda i: br[i].sum() / ar[i].sum()),
              '| preference removed (points)', ci(lambda i: g[i].mean()))

import numpy as np
from scipy import stats

def power(delta, sd, n, alpha=0.05):
    df = n - 1; nc = delta / (sd / np.sqrt(n)); tc = stats.t.ppf(1 - alpha / 2, df)
    return stats.nct.sf(tc, df, nc) + stats.nct.cdf(-tc, df, nc)

grid = np.arange(0.05, 1.5, 0.005)
for sd in [0.44, 0.47]:
    for n in [6, 12, 18]:
        p = np.array([power(x, sd, n) for x in grid])
        mde = grid[np.nanargmax(p >= 0.8)]
        print(f'sd {sd:.2f}  n {n:2d}  80%-power effect {mde:.2f} pts;  power at +0.3: {power(0.3, sd, n):.2f}  at +0.5: {power(0.5, sd, n):.2f}')
# Monte Carlo cross-check for n = 6 and 12, sd 0.47
rng = np.random.default_rng(0)
for n in [6, 12]:
    for delta in [0.42, 0.67]:
        hits = 0
        for _ in range(20000):
            x = rng.normal(delta, 0.47, n)
            t = x.mean() / (x.std(ddof=1) / np.sqrt(n))
            hits += abs(t) > stats.t.ppf(0.975, n - 1)
        print(f'MC n {n} delta {delta}: power {hits / 20000:.2f}')

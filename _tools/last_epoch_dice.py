"""Dice at the last epoch, which no test image selects: five-set mean of the training-time evaluation (logs), paired by seed."""
import os, re, numpy as np
L = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'evidence', 'logs')
def last(a, k=1): return np.array([np.mean([100 * float(l.split()[1]) for l in open(f'{L}/logs_{a}_s{s}.txt', errors='ignore') if l.startswith('mean:')][-k:]) for s in range(1, 7)])
for C, arms in (('S3FUP_L80', ('PVT_VANILLA', 'PVT_FLIP1', 'PVT_FLIP3X', 'PVT_VANILLA_3X_FLIP16', 'S3')), ('PRANETV2_S3FUP_L320', ('PRANETV2_VANILLA', 'PRANETV2_FLIP1', 'PRANETV2_FLIP3', 'PRANETV2_S3'))):
    for k in (1, 10):
        c = last(C, k); print('%s, last %d evaluation(s): %.2f' % (C, k, c.mean()))
        for a in arms:
            x = last(a, k); z = c - x; h = 2.571 * z.std(ddof=1) / 6 ** .5; print('   minus %-22s %.2f  %+.2f [%+.2f, %+.2f] %d/6' % (a, x.mean(), z.mean(), z.mean() - h, z.mean() + h, (z > 0).sum()))

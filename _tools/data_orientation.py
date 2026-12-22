"""Is the data itself orientation-asymmetric? Polyp position and image brightness, per split (DEC-35).

polyp x / y: label centroid from the image centre, share of width / height (+ = right / down).
brightness: right half minus left half, bottom half minus top half (0-1). Intervals: 95%, over images;
frames of one video are not independent, so they are too narrow.
"""
import os
from multiprocessing import Pool
import numpy as np
from PIL import Image
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'dataset')


def one(p):
    m = np.asarray(Image.open(p[1]).convert('L').resize((88, 88))) > 127
    g = np.asarray(Image.open(p[0]).convert('L').resize((88, 88)), float) / 255
    if not m.any():
        return None
    y, x = np.nonzero(m)
    return x.mean() / 87 - .5, y.mean() / 87 - .5, g[:, 44:].mean() - g[:, :44].mean(), g[44:].mean() - g[:44].mean()


if __name__ == '__main__':
    print('%-18s %5s' % ('split', 'n'), *('%24s' % c for c in ('polyp x', 'polyp y', 'brightness R-L', 'brightness B-T')))
    for s in ['TrainDataset'] + ['TestDataset/' + t for t in ('Kvasir', 'CVC-ClinicDB', 'CVC-ColonDB', 'CVC-300', 'ETIS-LaribPolypDB')]:
        st = lambda f: os.path.splitext(f)[0]
        i, k = (os.path.join(R, s, q) for q in ('images', 'masks'))
        I = {st(f): f for f in os.listdir(i) if f.endswith(('.png', '.jpg'))}
        J = [(os.path.join(i, I[st(f)]), os.path.join(k, f)) for f in sorted(os.listdir(k)) if f.endswith('.png') and st(f) in I]
        with Pool(4) as p:
            X = np.array([r for r in p.map(one, J, chunksize=16) if r])
        e = 1.96 * X.std(0, ddof=1) / len(X) ** .5
        print('%-18s %5d' % (s.split('/')[-1], len(X)), *('%24s' % ('%+.3f [%+.3f, %+.3f]' % (m, m - d, m + d)) for m, d in zip(X.mean(0), e)))

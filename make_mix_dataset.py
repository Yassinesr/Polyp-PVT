"""A copy of the data with a share of the images upside-down, made of links (DEC-39).

Each file is a link to the real image or to its checked upside-down copy in dataset_mirror
(make_mirror_dataset.py), so a mix takes no disk space. Which images are turned is drawn per seed and
per source (Kvasir and ClinicDB in training, each test set), so every source has the same share; a
larger share keeps the images of the smaller one. The test images are mixed alike: the checkpoint is
picked on them, as vanilla's is on upright and the mirror arm's on upside-down ones.

  python make_mix_dataset.py --share 25 --seed 1      # -> ./dataset_mix25_s1
"""
import argparse
import hashlib
import os
import shutil

import numpy as np
from PIL import Image

SETS = ['TrainDataset'] + ['TestDataset/' + s for s in ('CVC-300', 'CVC-ClinicDB', 'Kvasir', 'CVC-ColonDB', 'ETIS-LaribPolypDB')]


def turned(names, share, seed, tag):
    """The names shown upside-down: the first share% in an order fixed by seed and name."""
    order = sorted(names, key=lambda n: hashlib.sha256('{}|{}|{}'.format(seed, tag, n).encode()).hexdigest())
    return set(order[:round(share * len(names) / 100)])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--share', type=int, required=True); ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--src', default='./dataset'); ap.add_argument('--mirror', default='./dataset_mirror')
    ap.add_argument('--out', default=None)
    o = ap.parse_args(); assert 0 <= o.share <= 100
    out = o.out or './dataset_mix{}_s{}'.format(o.share, o.seed)
    if os.path.isdir(out):                               # only ever holds links made here
        assert not any(os.path.isfile(p) and not os.path.islink(p) for d, _, fs in os.walk(out) for p in (os.path.join(d, f) for f in fs)), out
        shutil.rmtree(out)
    report = []
    for s in SETS:
        P = {}
        for d in ('images', 'masks'):
            for k, root in (('up', o.src), ('down', o.mirror)):
                q = os.path.join(root, s, d); P[d, k] = {os.path.splitext(f)[0]: os.path.realpath(os.path.join(q, f))
                                                         for f in os.listdir(q) if f.lower().endswith(('.png', '.jpg', '.tif'))}
        names = sorted(P['images', 'up']); assert all(sorted(v) == names for v in P.values()), s
        groups = {'all': names}
        if s == 'TrainDataset':                          # ClinicDB files are numbered, Kvasir's are not
            groups = {'ClinicDB': [n for n in names if n.isdigit()], 'Kvasir': [n for n in names if not n.isdigit()]}
        down = set().union(*(turned(g, o.share, o.seed, s + k) for k, g in groups.items()))
        for d in ('images', 'masks'):
            os.makedirs(os.path.join(out, s, d))
            for n in names:
                os.symlink(P[d, 'down' if n in down else 'up'][n], os.path.join(out, s, d, n + '.png'))
        for n in names[::max(1, len(names) // 12)]:      # what training will read, against the real file
            for d, mode in (('images', 'RGB'), ('masks', 'L')):
                a, b = (np.asarray(Image.open(p).convert(mode)) for p in (P[d, 'up'][n], os.path.join(out, s, d, n + '.png')))
                assert np.array_equal(b, a[::-1] if n in down else a), (s, n)
        report.append('{} {}/{}'.format(s.split('/')[-1], len(down), len(names)) +
                      ''.join(' ({} {}/{})'.format(k, len(down & set(g)), len(g)) for k, g in groups.items() if k != 'all'))
    print('MIX READY {}: upside-down '.format(out) + ', '.join(report))

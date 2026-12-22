"""An upside-down copy of the data: every image and mask flipped top to bottom, lossless PNG (DEC-35).

Training on it from the usual ImageNet weights equals training on the real data from ImageNet weights
flipped upside-down, so it tells whether the polyp data or the pretraining sets the bias's direction.

  python make_mirror_dataset.py            # ./dataset -> ./dataset_mirror (Train + the five test sets)
"""
import os
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image

SRC, DST = (sys.argv[1:] + ['./dataset', './dataset_mirror'])[:2] if len(sys.argv) > 2 else ('./dataset', './dataset_mirror')
SETS = ['TrainDataset'] + ['TestDataset/' + s for s in ('CVC-300', 'CVC-ClinicDB', 'Kvasir', 'CVC-ColonDB', 'ETIS-LaribPolypDB')]


def one(job):
    a, b, mode = job
    im = Image.open(a).convert(mode)
    im.transpose(Image.FLIP_TOP_BOTTOM).save(b)
    assert np.array_equal(np.asarray(Image.open(b)), np.asarray(im)[::-1]), b


if __name__ == '__main__':
    jobs = []
    for s in SETS:
        for d, mode in (('images', 'RGB'), ('masks', 'L')):
            i, o = os.path.join(SRC, s, d), os.path.join(DST, s, d)
            os.makedirs(o, exist_ok=True)
            fs = [f for f in sorted(os.listdir(i)) if f.lower().endswith(('.png', '.jpg', '.tif'))]
            assert fs and len({os.path.splitext(f)[0] for f in fs}) == len(fs), i
            jobs += [(os.path.join(i, f), os.path.join(o, os.path.splitext(f)[0] + '.png'), mode) for f in fs]
            print(s, d, len(fs))
    with Pool(8) as p:
        p.map(one, jobs, chunksize=16)
    print('MIRROR READY: {} files checked, each the exact upside-down copy'.format(len(jobs)))

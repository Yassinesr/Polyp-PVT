"""Two copies of the training images that differ only in where the polyp's light comes from (DEC-36).

dataset_litlow:  every polyp's vertical brightness ramp raised by +D (log brightness per SD of height: lit more from below)
dataset_lithigh: the same edit with -D (lit more from above)
Same images, labels, edit size and soft edge, so two networks trained on them can differ only through the light's
direction. The test sets are not touched. The labels guide the edit.
"""
import os
from multiprocessing import Pool

import numpy as np
import torch
from PIL import Image

from cue_probe import ramp_edit

D = 0.15
SRC = './dataset/TrainDataset'


def one(job):
    a, b, stem = job
    torch.set_num_threads(1)
    im = Image.open(a).convert('RGB')
    m = Image.open(b).convert('L')
    y = torch.from_numpy(np.asarray(m.resize(im.size, Image.NEAREST)) > 127)[None, None]
    x = torch.from_numpy(np.asarray(im, np.float32) / 255).permute(2, 0, 1)[None]
    r = []
    for n, s in (('low', 1), ('high', -1)):
        e, r0 = ramp_edit(x, y, 'v', lambda _: s * D)
        o = './dataset_lit%s/TrainDataset/' % n
        q = (e[0].permute(1, 2, 0).numpy() * 255).round().astype('uint8')
        Image.fromarray(q).save(o + 'images/' + stem + '.png')
        m.save(o + 'masks/' + stem + '.png')
        r.append(ramp_edit(torch.from_numpy(q.astype(np.float32) / 255).permute(2, 0, 1)[None], y, 'v', lambda _: 0)[1])
    return r0, r[0], r[1]


if __name__ == '__main__':
    st = lambda f: os.path.splitext(f)[0]
    I = {st(f): f for f in os.listdir(SRC + '/images') if f.endswith(('.png', '.jpg'))}
    jobs = [('%s/images/%s' % (SRC, I[st(f)]), '%s/masks/%s' % (SRC, f), st(f))
            for f in sorted(os.listdir(SRC + '/masks')) if f.endswith('.png') and st(f) in I]
    assert len(jobs) == 1288, len(jobs)
    for n in ('low', 'high'):
        for k in ('images', 'masks'):
            os.makedirs('./dataset_lit%s/TrainDataset/%s' % (n, k), exist_ok=True)
    with Pool(8) as p:
        r = np.array(p.map(one, jobs, chunksize=16))
    r = r[~np.isnan(r).any(1)]
    print('LIT DATASETS READY: {} pairs each. Mean vertical ramp: real {:+.3f}, low {:+.3f}, high {:+.3f}; share brighter below: '
          'real {:.2f}, low {:.2f}, high {:.2f}'.format(len(jobs), *r.mean(0), *(r > 0).mean(0)))

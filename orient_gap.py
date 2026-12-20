"""Orientation gap: how much does a model's prediction change under each of the eight
orientations of the square (the dihedral group D4), not only the two flips?

For every image the model predicts the upright image and each transformed copy; each
transformed prediction is mapped back to the upright frame, both are thresholded at 0.5,
and the score is 1 - Dice(upright mask, mapped-back mask), averaged over images, as in
flip_gap.py (whose 'h' and 'v' columns this reproduces). No ground truth is used.

Transforms (NCHW, k = quarter turns counter-clockwise):
  h     left-right flip                   v     upside-down flip
  r180  half turn (= h then v)            r90   quarter turn          r270  three-quarter turn
  t     transpose (main diagonal)         at    anti-transpose (other diagonal)

ImageNet pretraining sees left-right flips only, so the question is which of the other
six the networks treat as "another image". Images are square (--testsize), so every
transform keeps the size.

Usage (as flip_gap.py; one TSV row per checkpoint and transform with --out):
  python orient_gap.py --pth_path ./model_pth/PVT_VANILLA_s1 --out orient_gap.tsv
  python orient_gap.py --host pranetv2 --host_root ../PraNet-V2/binary_seg --pth_path ./model_pth/PRANETV2_VANILLA_s1

WDNet (--host wdnet) is measured on the flips only: its decoder noise follows a flip
through hosts.py view(), and has no rotated counterpart.
"""
import os
import argparse

import torch

from hosts import HOSTS, get_host
from utils.dataloader import test_dataset
from Test_maps import resolve_checkpoint

TESTSETS = ['CVC-300', 'CVC-ClinicDB', 'Kvasir', 'CVC-ColonDB', 'ETIS-LaribPolypDB']
# name -> (forward transform, inverse transform), on NCHW tensors
TRANSFORMS = {
    'h':    (lambda t: torch.flip(t, [3]),          lambda t: torch.flip(t, [3])),
    'v':    (lambda t: torch.flip(t, [2]),          lambda t: torch.flip(t, [2])),
    'r180': (lambda t: torch.rot90(t, 2, [2, 3]),   lambda t: torch.rot90(t, 2, [2, 3])),
    'r90':  (lambda t: torch.rot90(t, 1, [2, 3]),   lambda t: torch.rot90(t, -1, [2, 3])),
    'r270': (lambda t: torch.rot90(t, -1, [2, 3]),  lambda t: torch.rot90(t, 1, [2, 3])),
    't':    (lambda t: t.transpose(2, 3),           lambda t: t.transpose(2, 3)),
    'at':   (lambda t: torch.rot90(t, 2, [2, 3]).transpose(2, 3),
             lambda t: torch.rot90(t.transpose(2, 3), 2, [2, 3])),
}
FLIPS_ONLY = ('h', 'v')
HOST = get_host('polyppvt')                 # set from --host below


def _predict(model, x, fwd=None, inv=None):
    """The 0.5-thresholded mask of the model's prediction for fwd(x), mapped back by inv."""
    view = getattr(HOST, 'view', None)      # hosts with view-dependent noise (WDNet)
    ctx = view(model, fwd) if view is not None and fwd is not None else None
    if ctx is not None:
        with ctx:
            p = torch.sigmoid(HOST.logit(HOST.heads(model(fwd(x)))))
    else:
        p = torch.sigmoid(HOST.logit(HOST.heads(model(x if fwd is None else fwd(x)))))
    if inv is not None:
        p = inv(p)
    return p > 0.5


def _one_minus_dice(a, b):
    inter = (a & b).sum().item()
    size = a.sum().item() + b.sum().item()
    return 1.0 - (2.0 * inter + 1.0) / (size + 1.0)


@torch.no_grad()
def orient_gap(model, image_root, gt_root, testsize, names):
    loader = test_dataset(image_root, gt_root, testsize)
    sums = {k: 0.0 for k in names}
    for _ in range(loader.size):
        image, _, _ = loader.load_data()
        x = image.cuda()
        m_o = _predict(model, x)
        for k in names:
            fwd, inv = TRANSFORMS[k]
            sums[k] += _one_minus_dice(m_o, _predict(model, x, fwd, inv))
    n = max(loader.size, 1)
    return {k: v / n for k, v in sums.items()}, loader.size


def _roots(name, opt):
    d = opt.train_path if name == 'train' else os.path.join(opt.test_path, name)
    return os.path.join(d, 'images/'), os.path.join(d, 'masks/')


def selftest():
    """Each inverse undoes its transform, and t, at, r90, r270 differ from each other."""
    x = torch.arange(2 * 3 * 4 * 4, dtype=torch.float32).view(2, 3, 4, 4)
    outs = {}
    for k, (fwd, inv) in TRANSFORMS.items():
        assert torch.equal(inv(fwd(x)), x), k
        outs[k] = fwd(x)
    keys = list(outs)
    for i in range(len(keys)):
        assert not torch.equal(outs[keys[i]], x), keys[i]
        for j in range(i + 1, len(keys)):
            assert not torch.equal(outs[keys[i]], outs[keys[j]]), (keys[i], keys[j])
    assert torch.equal(TRANSFORMS['r180'][0](x), torch.flip(x, [2, 3]))
    print('SELFTEST PASSED: 7 transforms, each inverted exactly, all distinct')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pth_path', type=str, nargs='+',
                        help='one or more checkpoint files or --train_save directories')
    parser.add_argument('--sets', type=str, nargs='+', default=TESTSETS,
                        help="'train' and/or test-set names")
    parser.add_argument('--train_path', type=str, default='./dataset/TrainDataset/')
    parser.add_argument('--test_path', type=str, default='./dataset/TestDataset/')
    parser.add_argument('--testsize', type=int, default=352)
    parser.add_argument('--out', type=str, default='', help='optional TSV file; rows are appended')
    parser.add_argument('--host', type=str, default='polyppvt', choices=sorted(HOSTS))
    parser.add_argument('--host_root', type=str, default=None)
    parser.add_argument('--selftest', action='store_true')
    opt = parser.parse_args()
    if opt.selftest:
        selftest()
        raise SystemExit(0)
    if not opt.pth_path:
        parser.error('--pth_path is required')
    HOST = get_host(opt.host, opt.host_root)
    names = list(FLIPS_ONLY) if opt.host == 'wdnet' else list(TRANSFORMS)

    lines = []
    for p in opt.pth_path:
        ck = resolve_checkpoint(p)
        model = HOST.build()
        model.load_state_dict(torch.load(ck, map_location='cpu'))
        model.cuda().eval()
        name = os.path.basename(os.path.normpath(p))
        if os.path.isfile(p):
            name = '{}/{}'.format(os.path.basename(os.path.dirname(os.path.abspath(p))), name[:-4])
        print('== {}  ({})'.format(name, ck))
        per_set = {}
        for s in opt.sets:
            g, n = orient_gap(model, *_roots(s, opt), opt.testsize, names)
            per_set[s] = g
            print('  {:<18s} n={:<5d} '.format(s, n) + '  '.join('{} {:.4f}'.format(k, g[k]) for k in names))
        test_sets = [s for s in opt.sets if s != 'train']
        for k in names:
            vals = [per_set[s][k] for s in opt.sets]
            tm = sum(per_set[s][k] for s in test_sets) / len(test_sets) if test_sets else float('nan')
            lines.append('\t'.join([name, k] + ['{:.4f}'.format(v) for v in vals] + ['{:.4f}'.format(tm)]))
        del model
        torch.cuda.empty_cache()

    header = '\t'.join(['checkpoint', 'transform'] + list(opt.sets) + ['test_mean'])
    print('\nORIENTATION GAP (1 - Dice between upright and mapped-back masks; lower = more invariant)')
    print('\n'.join([header] + lines))
    if opt.out:
        new = not os.path.isfile(opt.out)
        with open(opt.out, 'a') as f:
            f.write('\n'.join(([header] if new else []) + lines) + '\n')

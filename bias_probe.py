"""Why do polyp networks change their masks under a flip? Per-image evidence across networks.

For every test image and checkpoint it writes one row with:

  dice          Dice of the upright mask against the label (threshold 0.5)
  mc_h, mc_v    mask change under a left-right / upside-down flip: 1 - Dice(upright mask,
                mask of the flipped image flipped back), as flip_gap.py
  mc_r90        the same under a quarter turn
  mc_shift      the same under a 4-pixel diagonal shift (a control: a change that is not an
                orientation), compared on the overlap only
  index         the proposed orientation index: the mean of mc_h and mc_v
  dis_px        pixels where the upright and flipped-back masks disagree (h and v together)
  dis_band      share of those pixels within 5 px of the label's boundary
  dis_unsure    share of those pixels where the upright probability is between 0.2 and 0.8
  dis_fp, dis_fn  share of those pixels outside / inside the label
  area          label area as a share of the image
  off_centre    distance of the label's centroid from the image centre (0 = centre, 1 = corner)
  contrast      |mean grey inside the label - mean grey in a 15-px ring around it| (0-1)
  dark_border   share of the image's outer 10-px frame that is near-black (endoscope mask)
  mask_px       pixels of the upright mask (0 = the network finds nothing); label-free
  conf          mean upright probability over the upright mask, 0 when it is empty; label-free
                (both added 22 Dec for DEC-34; evidence/tables/bias_probe*.tsv predate them)

What the rows can answer (analysis: research/reports/BIAS_MECHANISM_1288.md, DEC-33):
  * orientation or generic instability? mc_h, mc_v against mc_shift
  * where the masks change: on the boundary, on unsure pixels, as missed or extra polyp
  * is the cause the image or the network? the same images unstable across networks
  * which image properties predict a high index (size, position, contrast, dark border)
  * is the index a label-free warning of failure? the index against dice, per network

Usage (same --host flags as flip_gap.py; one TSV, rows appended):
  python bias_probe.py --pth_path model_pth/PVT_VANILLA_s1 --out bias_probe.tsv
  python bias_probe.py --host pranetv2 --pth_path model_pth/PRANETV2_VANILLA_s1 --out bias_probe.tsv
  python bias_probe.py --selftest
"""
import os
import math
import argparse

import numpy as np
import torch
import torch.nn.functional as F

from hosts import HOSTS, get_host
from utils.dataloader import test_dataset
from Test_maps import resolve_checkpoint

TESTSETS = ['CVC-300', 'CVC-ClinicDB', 'Kvasir', 'CVC-ColonDB', 'ETIS-LaribPolypDB']
SHIFT = 4
HOST = get_host('polyppvt')
FIELDS = ['checkpoint', 'set', 'image', 'dice', 'mc_h', 'mc_v', 'mc_r90', 'mc_shift', 'index',
          'dis_px', 'dis_band', 'dis_unsure', 'dis_fp', 'dis_fn', 'area', 'off_centre', 'contrast',
          'dark_border', 'mask_px', 'conf']
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def _prob(model, x, fwd=None, inv=None):
    view = getattr(HOST, 'view', None)
    flip = fwd is not None and inv is fwd       # flips are their own inverse; view() takes flips only
    if view is not None and flip:
        with view(model, fwd):
            p = torch.sigmoid(HOST.logit(HOST.heads(model(fwd(x)))))
    else:
        p = torch.sigmoid(HOST.logit(HOST.heads(model(x if fwd is None else fwd(x)))))
    return p if inv is None else inv(p)


def _one_minus_dice(a, b):
    inter = (a & b).sum().item()
    return 1.0 - (2.0 * inter + 1.0) / (a.sum().item() + b.sum().item() + 1.0)


def _band(y, r=5):
    """Pixels within r of the label's boundary (dilation minus erosion)."""
    k = 2 * r + 1
    dil = F.max_pool2d(y, k, 1, r)
    ero = 1 - F.max_pool2d(1 - y, k, 1, r)
    return (dil - ero) > 0.5


HF = lambda t: torch.flip(t, [3])
VF = lambda t: torch.flip(t, [2])
R90 = lambda t: torch.rot90(t, 1, [2, 3])
R90I = lambda t: torch.rot90(t, -1, [2, 3])


def image_row(model, x, y):
    """One image: x normalised (1,3,H,W) on the model's device, y binary label (1,1,H,W) float."""
    p = _prob(model, x)
    m = p > 0.5
    yb = y > 0.5
    dice = 1.0 - _one_minus_dice(m, yb)
    mh = _prob(model, x, HF, HF) > 0.5
    mv = _prob(model, x, VF, VF) > 0.5
    mr = _prob(model, x, R90, R90I) > 0.5
    s = SHIFT
    ms = _prob(model, x, lambda t: torch.roll(t, (s, s), (2, 3)), lambda t: torch.roll(t, (-s, -s), (2, 3))) > 0.5
    crop = (Ellipsis, slice(s, -s), slice(s, -s))   # the shifted image's wrapped rows/columns are left out
    r = {'dice': dice, 'mc_h': _one_minus_dice(m, mh), 'mc_v': _one_minus_dice(m, mv),
         'mc_r90': _one_minus_dice(m, mr), 'mc_shift': _one_minus_dice(m[crop], ms[crop])}
    r['index'] = 0.5 * (r['mc_h'] + r['mc_v'])
    r['mask_px'] = int(m.sum().item())
    r['conf'] = p[m].mean().item() if r['mask_px'] else 0.0
    dis = (m ^ mh) | (m ^ mv)
    n = int(dis.sum().item())
    r['dis_px'] = n
    if n:
        r['dis_band'] = (dis & _band(y)).sum().item() / n
        r['dis_unsure'] = (dis & (p > 0.2) & (p < 0.8)).sum().item() / n
        r['dis_fp'] = (dis & ~yb).sum().item() / n
        r['dis_fn'] = (dis & yb).sum().item() / n
    else:
        r.update(dis_band=float('nan'), dis_unsure=float('nan'), dis_fp=float('nan'), dis_fn=float('nan'))
    H, W = y.shape[-2:]
    area = yb.float().mean().item()
    r['area'] = area
    if area > 0:
        ys, xs = torch.nonzero(yb[0, 0], as_tuple=True)
        cy, cx = ys.float().mean().item() / (H - 1), xs.float().mean().item() / (W - 1)
        r['off_centre'] = math.hypot(cy - 0.5, cx - 0.5) / math.hypot(0.5, 0.5)
        grey = ((x.cpu() * STD + MEAN).mean(1, keepdim=True)).to(y.device)
        ring = (F.max_pool2d(y, 31, 1, 15) > 0.5) & ~yb
        inside = grey[yb].mean().item()
        r['contrast'] = abs(inside - grey[ring].mean().item()) if ring.any() else float('nan')
    else:
        r.update(off_centre=float('nan'), contrast=float('nan'))
    grey = (x.cpu() * STD + MEAN).mean(1)[0]
    frame = torch.ones_like(grey, dtype=torch.bool)
    frame[10:-10, 10:-10] = False
    r['dark_border'] = (grey[frame] < 0.08).float().mean().item()
    return r


@torch.no_grad()
def probe(model, name, test_path, testsize, sets, device):
    rows = []
    for s in sets:
        d = os.path.join(test_path, s)
        loader = test_dataset(os.path.join(d, 'images/'), os.path.join(d, 'masks/'), testsize)
        for _ in range(loader.size):
            image, gt, img_name = loader.load_data()
            x = image.to(device)
            g = torch.from_numpy(np.asarray(gt, np.float32) / (np.asarray(gt).max() + 1e-8))[None, None]
            y = F.interpolate(g, size=x.shape[-2:], mode='nearest').to(device)
            r = image_row(model, x, (y > 0.5).float())
            r.update(checkpoint=name, set=s, image=img_name)
            rows.append(r)
    return rows


def fmt(v):
    return '{:.4f}'.format(v) if isinstance(v, float) else str(v)


def selftest():
    """A flip-equivariant model scores 0 under the flips; a shifted copy is compared on the overlap only."""
    class Eq(torch.nn.Module):
        def forward(self, x):
            return [x[:, :1] * 10, x[:, :1] * 0]
    global HOST
    torch.manual_seed(0)
    x = torch.randn(1, 3, 64, 64)
    y = (torch.rand(1, 1, 64, 64) > 0.7).float()
    r = image_row(Eq(), x, y)
    assert r['mc_h'] == 0 and r['mc_v'] == 0 and r['mc_r90'] == 0, r
    assert r['mc_shift'] == 0, r                     # equivariant to the shift too, on the overlap
    assert r['dis_px'] == 0 and math.isnan(r['dis_band'])
    assert r['mask_px'] == int((x[:, :1] > 0).sum()) and 0.5 < r['conf'] <= 1
    e = image_row(Eq(), -x.abs(), y)                 # finds nothing in any orientation: index 0, mask_px 0
    assert e['index'] == 0 and e['mask_px'] == 0 and e['conf'] == 0.0
    blob = torch.zeros(1, 1, 64, 64); blob[..., 20:40, 10:30] = 1
    assert _band(blob).sum() > 0 and not _band(blob)[0, 0, 0, 0]
    print('SELFTEST PASSED: equivariant model scores 0 under every transform; boundary band and overlap crop behave')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--pth_path', nargs='+')
    ap.add_argument('--sets', nargs='+', default=TESTSETS)
    ap.add_argument('--test_path', default='./dataset/TestDataset/')
    ap.add_argument('--testsize', type=int, default=352)
    ap.add_argument('--out', default='bias_probe.tsv')
    ap.add_argument('--host', default='polyppvt', choices=sorted(HOSTS))
    ap.add_argument('--host_root', default=None)
    ap.add_argument('--selftest', action='store_true')
    opt = ap.parse_args()
    if opt.selftest:
        selftest()
        raise SystemExit(0)
    if not opt.pth_path:
        ap.error('--pth_path is required')
    HOST = get_host(opt.host, opt.host_root)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    for p in opt.pth_path:
        ck = resolve_checkpoint(p)
        model = HOST.build()
        model.load_state_dict(torch.load(ck, map_location='cpu'))
        model.to(device).eval()
        name = os.path.basename(os.path.normpath(p))
        rows = probe(model, name, opt.test_path, opt.testsize, opt.sets, device)
        new = not os.path.isfile(opt.out)
        if not new and open(opt.out).readline().rstrip('\n').split('\t') != FIELDS:
            raise SystemExit('{} has other columns; use a new --out'.format(opt.out))
        with open(opt.out, 'a') as f:
            if new:
                f.write('\t'.join(FIELDS) + '\n')
            for r in rows:
                f.write('\t'.join(fmt(r[k]) for k in FIELDS) + '\n')
        print('== {}: {} images, index {:.4f}, dice {:.4f}'.format(
            name, len(rows), np.mean([r['index'] for r in rows]), np.mean([r['dice'] for r in rows])))
        del model
        torch.cuda.empty_cache()

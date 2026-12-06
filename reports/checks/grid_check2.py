"""Second check: after a one-cell roll, are flipped-back features the upright
network's features on the input translated by one pixel?  And how much does
the roll help on a smooth input and on a real polyp image (352 x 352)?

Same PVT-v2-like padded chain as grid_check.py (k7 s4 p3, then k3 s2 p1 x3),
with left-right symmetric random kernels and ReLU. Horizontal flip only.
"""
import sys
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

torch.manual_seed(0)
C = 8
SPECS = [(7, 4, 3), (3, 2, 1), (3, 2, 1), (3, 2, 1)]


def sym_w(cin, cout, k):
    w = torch.randn(cout, cin, k, k)
    return 0.5 * (w + torch.flip(w, dims=[-1]))


WS = [sym_w(3 if i == 0 else C, C, k) for i, (k, s, p) in enumerate(SPECS)]


def chain(x):
    outs = []
    for i, (k, s, p) in enumerate(SPECS):
        x = torch.relu(F.conv2d(x, WS[i], stride=s, padding=p))
        outs.append(x)
    return outs


def rel(a, b):
    return float((a - b).norm() / (b.norm() + 1e-12))


def interior(t, m=2):
    return t[..., m:-m]


def report(name, x):
    H = x.shape[-1]
    up = chain(x)
    fl = [torch.flip(t, dims=[-1]) for t in chain(torch.flip(x, dims=[-1]))]
    # input moved right by one pixel: x1[..., i] = x[..., i - 1]
    x1 = torch.zeros_like(x)
    x1[..., 1:] = x[..., :-1]
    up1 = chain(x1)
    print(name)
    for i, (u, f, u1) in enumerate(zip(up, fl, up1)):
        s = 4 * 2 ** i
        a = rel(interior(f), interior(u))
        r = rel(interior(f[..., :-1]), interior(u[..., 1:]))        # flipped-back[j] vs upright[j+1]
        t = rel(interior(f[..., :-1]), interior(u1[..., 1:]))       # flipped-back[j] vs upright-net-on-shifted-input[j + 1]
        print(f'  stage {i + 1} (stride {s:2d}): index-aligned {a:.3f} | one-cell roll {r:.3f} '
              f'| roll vs upright-on-input-shifted-1px {t:.4f}')


x = torch.randn(1, 3, 352, 352)
report('white noise, 352', x)

# smooth random field: blur noise with a Gaussian of sigma 6 px
g = torch.exp(-0.5 * (torch.arange(-18, 19).float() / 6.0) ** 2)
g = g / g.sum()
k2 = (g[:, None] * g[None, :])[None, None].repeat(3, 1, 1, 1)
xs = F.conv2d(F.pad(x, (18, 18, 18, 18), mode='reflect'), k2, groups=3)
xs = xs / xs.std()
report('smooth field (sigma 6 px), 352', xs)

if len(sys.argv) > 1:
    im = Image.open(sys.argv[1]).convert('RGB').resize((352, 352), Image.BILINEAR)
    xr = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1)[None]
    xr = (xr - xr.mean()) / xr.std()
    report('real polyp image (ETIS 1.png), 352', xr)

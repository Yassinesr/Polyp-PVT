"""Grid-only flip-back error of the real backbones used by the hosts.

Every Conv2d kernel is made left-right symmetric, so each network is exactly
flip-equivariant in the continuum (linear layers, LayerNorm, attention and
pooling are pointwise or symmetric); what remains after flipping a feature map
back is caused by the sampling grids. Random init, eval mode (no DropPath, BN
with running stats). Horizontal flip; for a square input the vertical flip has
the same geometry.

  argv[1] = polyp-pvt lib dir (pvtv2.py), argv[2] = BACFR backbones dir
  (Res2Net_v1b.py), argv[3] = a real image.
"""
import sys
import warnings
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

warnings.filterwarnings('ignore')
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, sys.argv[2])
from pvtv2 import pvt_v2_b2                      # noqa: E402
from Res2Net_v1b import res2net50_v1b_26w_4s     # noqa: E402

torch.manual_seed(0)


def symmetrize(model):
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, nn.Conv2d):
                m.weight.copy_(0.5 * (m.weight + torch.flip(m.weight, dims=[-1])))
    return model.eval()


def res2net_stages(net, x):
    x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
    outs = []
    for layer in [net.layer1, net.layer2, net.layer3, net.layer4]:
        x = layer(x)
        outs.append(x)
    return outs


def rel(a, b):
    return float((a - b).norm() / (b.norm() + 1e-12))


def load(path, size):
    im = Image.open(path).convert('RGB').resize((size, size), Image.BILINEAR)
    x = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1)[None]
    return (x - x.mean()) / x.std()


pvt = symmetrize(pvt_v2_b2())
r2n = symmetrize(res2net50_v1b_26w_4s(pretrained=False))
for name, fn in [('PVT-v2-b2 (polyp-pvt/lib/pvtv2.py)', lambda x: pvt(x)),
                 ('Res2Net-50 v1b 26w4s (BACFR lib/backbones)', lambda x: res2net_stages(r2n, x))]:
    for size in [352, 353]:
        x = load(sys.argv[3], size)
        with torch.no_grad():
            up = fn(x)
            fl = [torch.flip(t, dims=[-1]) for t in fn(torch.flip(x, dims=[-1]))]
        cells = []
        for i, (u, f) in enumerate(zip(up, fl)):
            a = rel(f[..., 1:-1], u[..., 1:-1])
            r = rel(f[..., 1:-2], u[..., 2:-1])
            cells.append(f'stage {i + 1} ({u.shape[-1]:3d} wide): {a:.3f} -> {r:.3f}')
        print(f'{name}, input {size}: index-aligned -> one-cell roll')
        for c in cells:
            print('   ' + c)

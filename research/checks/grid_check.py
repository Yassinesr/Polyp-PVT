"""Check where flipped-back features land in a PVT-v2-like patch-embedding chain.

Kernels are made symmetric under the horizontal flip, so the chain is exactly
flip-equivariant in the continuum; any residual comes from the sampling grids.
Stages mimic lib/pvtv2.py: k7 s4 p3, then k3 s2 p1 three times (padding = k // 2).
Optionally adds an unpadded k=R, s=R "spatial reduction" branch per stage.
"""
import torch
import torch.nn.functional as F

torch.manual_seed(0)
C = 8
SPECS = [(7, 4, 3), (3, 2, 1), (3, 2, 1), (3, 2, 1)]
SR = [8, 4, 2, 1]


def sym_w(cin, cout, k):
    w = torch.randn(cout, cin, k, k)
    return 0.5 * (w + torch.flip(w, dims=[-1]))          # symmetric left-right


WS = [sym_w(3 if i == 0 else C, C, k) for i, (k, s, p) in enumerate(SPECS)]
WSR = [sym_w(C, C, r) if r > 1 else None for r in SR]


def chain(x, use_sr):
    outs = []
    for i, (k, s, p) in enumerate(SPECS):
        x = torch.relu(F.conv2d(x, WS[i], stride=s, padding=p))
        if use_sr and WSR[i] is not None:
            r = SR[i]
            kv = F.conv2d(x, WSR[i], stride=r)              # unpadded, kernel = stride
            # broadcast the reduced map back (nearest) and mix it in, as attention would
            up = F.interpolate(kv, size=x.shape[-2:], mode='nearest')
            x = x + 0.1 * up
        outs.append(x)
    return outs


def rel(a, b):
    return float((a - b).norm() / (b.norm() + 1e-12))


for H, use_sr in [(352, False), (352, True), (353, False), (353, True)]:
    x = torch.randn(1, 3, H, H)
    up = chain(x, use_sr)
    fl = [torch.flip(t, dims=[-1]) for t in chain(torch.flip(x, dims=[-1]), use_sr)]
    print(f'H={H} spatial-reduction branch={use_sr}')
    for i, (u, f) in enumerate(zip(up, fl)):
        stride = 4 * 2 ** i
        aligned = rel(f, u)
        # one-cell roll: compare flipped-back[j] with upright[j + 1] along width
        rolled = rel(f[..., :-1], u[..., 1:])
        # best integer roll in cells, searched over -2..2
        best = min(((rel(f[..., max(0, -d):f.shape[-1] - max(0, d)],
                         u[..., max(0, d):u.shape[-1] - max(0, -d)]), d) for d in range(-2, 3)))
        print(f'  stage {i + 1} (stride {stride:2d}, width {u.shape[-1]:3d}): '
              f'index-aligned {aligned:.3f}  one-cell roll {rolled:.3f}  best roll {best[1]:+d} cells -> {best[0]:.3f}')

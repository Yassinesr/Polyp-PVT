"""Feature flip gap: is there room for a feature-level flip pull?

Step 1 of the feature-level check (FCT novelty report, 1 Dec 2026). Before training a loss that
pulls the flipped views' intermediate features together, measure on the EXISTING checkpoints
whether each backbone stage is still far from flip-equivariant, compared with the floor that the
network's sampling grid allows. Inference only, on training images only.

For each image x, flip T (h = width, v = height) and backbone stage, the stage's feature map
F(x) is compared with T^-1 F(T x), the flipped view's features flipped back:

  gap        mean over cells of 1 - cos(F(x)_p, T^-1 F(T x)_p), each channel matched to itself:
             the quantity a cosine feature pull would minimise.
  floor      the same gap for a NULL copy of the checkpoint whose conv kernels are averaged with
             their mirror image. That copy is exactly flip-equivariant except for the sampling
             grids of strided layers (PVT-v2's padded patch embeddings put a flipped-back map
             stride - 1 pixels off its upright map). A pull cannot go below this floor; pushing
             toward it only trains invariance to small shifts, which blurs.
  map gap    (stages 2 and 3) the share of the upright map's variance that the flipped-back map
             cannot predict through the best affine map between channels (0 = fully predictable,
             1 = no better than the mean), fitted on half the images and scored on the other half
             (after Lenc and Vedaldi). Like the cosine gap it is on a squared scale. It ignores how
             channels are ordered or mixed: a stage that represents a flip by swapping channels
             (mirrored filter pairs) has a large gap but a small map gap, and a pull that matches
             each channel to itself would fight it there. Its floor comes from the null copy.
  rel gap    ||F(x) - T^-1 F(T x)|| / ||F(x)|| over the same cells, for comparison with the grid
             table of the report.

The flipped-back map is compared at the alignment (same cell, or one cell either way along the
flipped axis) where the NULL copy agrees best: a property of the grid, not of training. One
border cell at each end of the flipped axis is left out.

Pre-specified reading (fixed on 1 Dec 2026, before any measurement)
  * Candidate stages: 2 and 3. Stage 1 holds mirrored filter pairs that a pull would fight;
    stage 4 feeds the outputs, which the labels already pin (the output-level term was null).
  * On the views-alone checkpoints (S3, PRANETV2_S3), mean over seeds, a candidate stage has
    ROOM for a flip if  gap >= 2 x floor  AND  map gap >= 2 x map floor:  at least half of the
    remaining mismatch is real asymmetry rather than grid offset, and no channel map explains it.
  * NO-GO for a network: no candidate stage has room for either flip. A feature pull is then
    predicted to do nothing on that network, and its training runs are skipped.
  * GO: the stage and flip with the largest gap / floor among those with room become the
    configuration to pre-register for a training test (layer, flip, alignment); lambda is then
    set from training signals only, never from test Dice.
  * The vanilla and FCT checkpoints are context: how much of vanilla's gap the views already
    removed, and whether the output-level consistency moved the features at all.
  This check says whether there is room for a pull. It cannot say whether a pull raises Dice.

Origin check and position probe (rules fixed on 1 Dec 2026, 13:40 UTC, before either was
measured; from the council of 1 Dec)
  * --imagenet also measures the network as built, with its untouched ImageNet backbone and no
    checkpoint loaded, as arm IMAGENET. ImageNet training flips images horizontally but never
    vertically, so part of the asymmetry may be inherited rather than learned from polyp data.
  * Kill rule. Non-remappable excess = map gap - map floor. On Polyp-PVT at stage 3, for each
    flip, inherited share = excess(IMAGENET) / excess(views alone, mean over seeds). The feature
    pull is CANCELLED if the inherited share is >= 0.8 for both flips; if it is >= 0.8 for one
    flip only, the pull is built for the other flip alone. PraNet-V2 (secondary) uses the same
    rule at stage 3 for the vertical flip only (its horizontal flip had no room).
  * Position probe (stages 2 and 3). A linear probe, fitted on half the images and scored on the
    other half, predicts each cell's signed position along the flipped axis (-1 at one edge,
    +1 at the other) from (a) the upright features, (b) the flip residual F(x) - T^-1 F(T x),
    (c) the null copy's residual. A position mechanism may be claimed later only if, on the
    views-alone runs at stage 3 (mean over seeds), the residual's R^2 is >= 0.25 and >= 2 x the
    null copy's, for the flip(s) that are pulled.

Controls for the origin claim (rules fixed on 14 Dec 2026, before either control was measured)
  * --random N measures the same network with N random initialisations (arm RANDOM): every layer
    redrawn with its own default initialiser, batch-norm statistics re-estimated on the same 200
    images. It separates the weights from the architecture: padding, patch embeddings or
    positional code could break flip symmetry with any weights.
  * --imagenet or --random also measure the vanilla checkpoints (default arms: vanilla and views
    alone), so the inherited share is reported against the network the paper calls biased.
  * Reading, stage 3, each flip, excess = map gap - map floor (means over seeds / inits):
      vanilla share  = excess(IMAGENET) / excess(vanilla):  >= 0.8 -> inherited in vanilla;
                       below -> learned in polyp training.
      pretraining    = excess(IMAGENET) / excess(RANDOM):    >= 2   -> created by pretraining;
                       <= 0.8 -> reduced by pretraining; between -> left as in random weights.
                       excess(RANDOM) <= 0 -> random weights are symmetric: the asymmetry is in
                       the pretrained weights.
      left-right vs upside-down: pretraining reduced the left-right asymmetry more if
                       pretraining(h) <= 0.8 x pretraining(v).
  * The controls measure backbone features, not output masks; a random network's masks mean
    nothing, so the link to the mask-level flip gap stays an inference.

Usage (on the GPU machine, from the polyp-pvt folder; one network per call):
  python feature_flip_gap.py --out feature_flip_gap.tsv 2>&1 | tee feature_flip_gap_pvt.txt
  python feature_flip_gap.py --host pranetv2 --host_root ../PraNet-V2/binary_seg \\
      --out feature_flip_gap.tsv 2>&1 | tee feature_flip_gap_pranetv2.txt
  python feature_flip_gap.py --imagenet --out feature_origin.tsv 2>&1 | tee feature_origin_pvt.txt
  python feature_flip_gap.py --host pranetv2 --host_root ../PraNet-V2/binary_seg --imagenet \\
      --out feature_origin.tsv 2>&1 | tee feature_origin_pranetv2.txt
  python feature_flip_gap.py --imagenet --random 3 --out feature_controls.tsv 2>&1 | tee feature_controls_pvt.txt
  python feature_flip_gap.py --host pranetv2 --host_root ../PraNet-V2/binary_seg --imagenet --random 3 \\
      --out feature_controls.tsv 2>&1 | tee feature_controls_pranetv2.txt
  python feature_flip_gap.py --selftest          # CPU checks of the measurement itself

Defaults: the vanilla, views-alone and FCT arms of the chosen host (with --imagenet or --random:
the vanilla and views-alone arms), seeds 1-6, 200 training images drawn once with a fixed seed
(the same images for every checkpoint), size 352.
"""
import argparse
import copy
import os
import random
import statistics as st
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

FLIPS = (('h', 3), ('v', 2))          # NCHW: dim 3 = width, dim 2 = height
ALIGNS = (-1, 0, 1)                   # cells, along the flipped axis
BORDER = 1                            # cells left out at each end of the flipped axis
RATIO = 2.0                           # pre-specified: room if gap >= RATIO x floor (both gaps)
CANDIDATES = (2, 3)                   # pre-specified candidate stages (1-based)
ARMS = {'polyppvt': ['PVT_VANILLA', 'S3', 'S3LMUP'],
        'pranetv2': ['PRANETV2_VANILLA', 'PRANETV2_S3', 'PRANETV2_S3LMUP']}
VIEWS = {'polyppvt': 'S3', 'pranetv2': 'PRANETV2_S3'}
VANILLA = {'polyppvt': 'PVT_VANILLA', 'pranetv2': 'PRANETV2_VANILLA'}
CTRL_STAGE = 3                        # pre-specified control rules (14 Dec 2026, see the header)
CTRL_VANILLA, CTRL_CREATED, CTRL_REDUCED, CTRL_HV = 0.8, 2.0, 0.8, 0.8
RANDOM_SEED0 = 1000                   # random init k uses torch seed RANDOM_SEED0 + k
KILL_STAGE, KILL_SHARE = 3, 0.8       # pre-specified origin rule (see the header)
KILL_FLIPS = {'polyppvt': ('h', 'v'), 'pranetv2': ('v',)}
PROBE_R2, PROBE_X = 0.25, 2.0         # pre-specified position rule (see the header)
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


# ---------------------------------------------------------------- reading the stage maps
class _Stop(Exception):
    """Raised by the last hook so that the decoder is never run."""


def stage_modules(model, host_name):
    """Names of the modules whose outputs are the backbone stages.

    PVT-v2 hosts: the backbone itself, which returns its four stage maps as a list.
    Res2Net hosts (PraNet-V2): the shallowest modules named layer1 .. layer4."""
    names = [n for n, _ in model.named_modules()]
    if host_name in ('polyppvt', 'asgnet') and 'backbone' in names:
        return ['backbone']
    found = []
    for k in (1, 2, 3, 4):
        cand = [n for n in names if n == 'layer%d' % k or n.endswith('.layer%d' % k)]
        if not cand:
            raise ValueError('no module named layer%d in this model; pass --stages' % k)
        found.append(min(cand, key=lambda n: n.count('.')))
    return found


class StageTap:
    """Forward hooks that collect the stage maps (in fp32) and stop the forward after the last."""

    def __init__(self, model, names):
        mods = dict(model.named_modules())
        self.maps, self.handles = [], []
        if len(names) == 1:                       # one module returning a list of stage maps
            self.handles.append(mods[names[0]].register_forward_hook(self._list_hook))
        else:
            for i, n in enumerate(names):
                self.handles.append(mods[n].register_forward_hook(self._hook(i == len(names) - 1)))

    def _list_hook(self, module, inp, out):
        self.maps = [o.float() for o in out]
        raise _Stop

    def _hook(self, last):
        def hook(module, inp, out):
            self.maps.append(out.float())
            if last:
                raise _Stop
        return hook

    def __call__(self, model, x):
        self.maps = []
        try:
            model(x)
        except _Stop:
            pass
        return self.maps

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def symmetrized(model, dim):
    """A copy of `model` whose conv kernels are averaged with their mirror image along the image
    axis `dim` (3 = width, 2 = height). Attention, norms, pools and 1x1 layers are already
    flip-equivariant, so the copy is equivariant up to the sampling grids. Make copies BEFORE
    attaching a StageTap: a deep copy would carry the hooks along."""
    null = copy.deepcopy(model)
    kd = -1 if dim == 3 else -2
    with torch.no_grad():
        for m in null.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                m.weight.copy_(0.5 * (m.weight + m.weight.flip(kd)))
    return null.eval()


def randomize(model, seed):
    """Redraw every weight of `model` in place with its layer's default initialiser (seeded).
    Layers without reset_parameters() that own weights directly get N(0, 0.02) (matrices) or
    zeros (vectors); their names are returned so the log shows what was not covered."""
    torch.manual_seed(seed)
    fallback = []
    with torch.no_grad():
        for name, m in model.named_modules():
            own = list(m.named_parameters(recurse=False))
            if own and hasattr(m, 'reset_parameters'):
                m.reset_parameters()          # batch norm: also resets its running statistics
            elif own:
                for pn, p in own:
                    nn.init.normal_(p, 0.0, 0.02) if p.dim() > 1 else nn.init.zeros_(p)
                    fallback.append('{}.{}'.format(name, pn) if name else pn)
            elif hasattr(m, 'reset_running_stats'):
                m.reset_running_stats()
    return fallback


def calibrate_bn(model, images, batch, device):
    """Re-estimate batch-norm statistics on `images` (cumulative average, no gradients), so a
    randomly initialised network is measured with sensible normalisation. Returns the number of
    batch-norm layers; 0 means nothing to do."""
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    if not bns:
        return 0
    saved = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
    model.train()
    with torch.no_grad():
        for i in range(0, len(images), batch):
            model(torch.stack(images[i:i + batch]).to(device))
    for m, mo in zip(bns, saved):
        m.momentum = mo
    model.eval()
    return len(bns)


# ---------------------------------------------------------------- the comparisons
def _crop(a, b_back, dim, shift):
    n = a.shape[dim] - 2 * BORDER
    return a.narrow(dim, BORDER, n), b_back.narrow(dim, BORDER + shift, n)


def compare(a, b_back, dim, shift):
    """Upright map `a` against the flipped-back map `b_back` taken `shift` cells over along `dim`.
    Per-image (cos gap, rel gap), each a 1-D tensor."""
    A, B = _crop(a, b_back, dim, shift)
    cos = F.cosine_similarity(A, B, dim=1, eps=1e-8)                     # N, H, W
    rel = (A - B).flatten(1).norm(dim=1) / (A.flatten(1).norm(dim=1) + 1e-12)
    return (1 - cos).flatten(1).mean(1), rel


class MapFit:
    """Sufficient statistics for the affine channel map x ~ y M + b, on two folds of images."""

    def __init__(self):
        self.s = [None, None]

    def add(self, a, b_back, dim, shift, folds):
        A, B = _crop(a, b_back, dim, shift)
        c = A.shape[1]
        for k in (0, 1):
            idx = (folds == k).nonzero().flatten()
            if idx.numel() == 0:
                continue
            X = A[idx].permute(0, 2, 3, 1).reshape(-1, c).double()
            Y = B[idx].permute(0, 2, 3, 1).reshape(-1, c).double()
            new = [X.shape[0], X.sum(0), Y.sum(0), Y.T @ Y, Y.T @ X, (X * X).sum()]
            self.s[k] = new if self.s[k] is None else [u + v for u, v in zip(self.s[k], new)]

    @staticmethod
    def _centred(s):
        n, sx, sy, yy, yx, xx = s
        mx, my = sx / n, sy / n
        return n, mx, my, yy - n * torch.outer(my, my), yx - n * torch.outer(my, mx), xx - n * (mx * mx).sum()

    def gap(self):
        """RSS / TSS on each fold, with the map fitted on the other fold; pooled over folds. The
        share of the upright map's variance left unexplained: 0 = fully predictable, 1 = no better
        than the mean."""
        if None in self.s:
            return float('nan')
        rss = tss = 0.0
        for fit, ev in ((0, 1), (1, 0)):
            n_fit, mx, my, cyy, cyx, _ = self._centred(self.s[fit])
            if n_fit < 10 * cyy.shape[0]:
                print('!! channel map fitted on {} cells for {} channels: too few, use more --n_images'.format(
                    n_fit, cyy.shape[0]))
            M = torch.linalg.pinv(cyy, rtol=1e-10, hermitian=True) @ cyx
            b = mx - my @ M
            n, ex, ey, eyy, eyx, exx = self._centred(self.s[ev])
            r = exx - 2 * (M * eyx).sum() + (M * (eyy @ M)).sum() + n * ((ex - ey @ M - b) ** 2).sum()
            rss += max(r.item(), 0.0)
            tss += exx.item()
        return rss / tss if tss > 0 else float('nan')


class ProbeFit:
    """Sufficient statistics for a linear probe y ~ x w + b on two folds of images, where y is a
    cell's signed position along the flipped axis (-1 at one edge, +1 at the other)."""

    def __init__(self):
        self.s = [None, None]

    def add(self, X, a, dim, folds):
        """X: maps (N, C, H, W) already cropped like A in _crop; `a` gives the full axis length."""
        L = a.shape[dim]
        pos = (2 * torch.arange(BORDER, L - BORDER, device=X.device, dtype=torch.float64) - (L - 1)) / (L - 1)
        shape = (1, 1, -1) if dim == 3 else (1, -1, 1)
        y_map = pos.view(shape).expand(X.shape[0], X.shape[2], X.shape[3])
        f_map = folds.view(-1, 1, 1).expand_as(y_map)
        c = X.shape[1]
        Xr = X.permute(0, 2, 3, 1).reshape(-1, c).double()
        y, fr = y_map.reshape(-1), f_map.reshape(-1)
        for k in (0, 1):
            m = fr == k
            if not bool(m.any()):
                continue
            Xk, yk = Xr[m], y[m]
            new = [Xk.shape[0], Xk.sum(0), yk.sum(), (yk * yk).sum(), Xk.T @ Xk, Xk.T @ yk]
            self.s[k] = new if self.s[k] is None else [u + v for u, v in zip(self.s[k], new)]

    def r2(self):
        """1 - SSE / TSS on each fold with the probe fitted on the other fold; pooled over folds."""
        if None in self.s:
            return float('nan')
        sse = tss = 0.0
        for fit, ev in ((0, 1), (1, 0)):
            n, sx, sy, _, xx, xy = self.s[fit]
            if n < 10 * xx.shape[0]:
                print('!! position probe fitted on {} cells for {} channels: too few, use more --n_images'.format(
                    n, xx.shape[0]))
            m, c = sx / n, sy / n
            cxx = xx - n * torch.outer(m, m)
            lam = 1e-3 * torch.diagonal(cxx).mean().clamp(min=1e-12)     # light ridge: stable with few images
            w = torch.linalg.solve(cxx + lam * torch.eye(cxx.shape[0], dtype=cxx.dtype, device=cxx.device),
                                   xy - n * m * c)
            n2, sx2, sy2, syy2, xx2, xy2 = self.s[ev]
            a = syy2 - 2 * c * sy2 + n2 * c * c                       # sum (y - c)^2
            b = xy2 - m * sy2 - c * sx2 + n2 * c * m                  # sum (y - c)(x - m)
            q = xx2 - torch.outer(m, sx2) - torch.outer(sx2, m) + n2 * torch.outer(m, m)
            sse += max((a - 2 * (b @ w) + w @ (q @ w)).item(), 0.0)
            tss += (syy2 - sy2 * sy2 / n2).item()
        return 1.0 - sse / tss if tss > 0 else float('nan')


@torch.no_grad()
def measure(model, names, images, batch, device, map_stages=CANDIDATES):
    """Per flip and stage, at the null copy's best alignment: the gaps of the model and of its null
    copy over `images` (3xSxS tensors). Returns (rows, shapes)."""
    nulls = {f: symmetrized(model, d) for f, d in FLIPS}           # copies first, then hooks
    tap = StageTap(model, names)
    ntap = {f: StageTap(nulls[f], names) for f, _ in FLIPS}

    def views(net, t, x, d):
        return t(net, x), [m.flip(d) for m in t(net, x.flip(d))]

    try:
        # the alignment is a property of the grid: read it off the null copies on the first images
        pre = {}
        for i in range(0, min(len(images), 32), batch):
            x0 = torch.stack(images[i:min(i + batch, 32)]).to(device)
            for f, d in FLIPS:
                nu, nfb = views(nulls[f], ntap[f], x0, d)
                for s in range(len(nu)):
                    for a in ALIGNS:
                        pre[(f, s + 1, a)] = pre.get((f, s + 1, a), 0.0) + compare(nu[s], nfb[s], d, a)[0].sum().item()
        align = {(f, s): min(ALIGNS, key=lambda a: pre[(f, s, a)]) for (f, s, _) in pre}
        sums, fits, probes, shapes, count = {}, {}, {}, None, 0
        for i in range(0, len(images), batch):
            x = torch.stack(images[i:i + batch]).to(device)
            folds = torch.arange(i, i + x.shape[0], device=device) % 2
            up = tap(model, x)
            shapes = [tuple(m.shape[1:]) for m in up]
            for f, d in FLIPS:
                fb = [m.flip(d) for m in tap(model, x.flip(d))]
                nu, nfb = views(nulls[f], ntap[f], x, d)
                for s in range(len(up)):
                    for which, a, b in (('model', up[s], fb[s]), ('null', nu[s], nfb[s])):
                        for sh in ALIGNS:
                            cg, rg = compare(a, b, d, sh)
                            acc = sums.setdefault((f, s + 1, sh, which), [0.0, 0.0])
                            acc[0] += cg.sum().item()
                            acc[1] += rg.sum().item()
                        if s + 1 in map_stages:
                            fits.setdefault((f, s + 1, which), MapFit()).add(a, b, d, align[(f, s + 1)], folds)
                            A, B = _crop(a, b, d, align[(f, s + 1)])
                            key = 'res' if which == 'model' else 'nres'
                            probes.setdefault((f, s + 1, key), ProbeFit()).add(A - B, a, d, folds)
                            if which == 'model':
                                probes.setdefault((f, s + 1, 'feat'), ProbeFit()).add(A, a, d, folds)
            count += x.shape[0]
    finally:
        for t in [tap] + list(ntap.values()):
            t.remove()

    rows = []
    for f, _ in FLIPS:
        for s in range(1, len(shapes) + 1):
            sh = align[(f, s)]
            best = min(ALIGNS, key=lambda a: sums[(f, s, a, 'null')][0])
            if best != sh:
                print('!! flip {} stage {}: alignment {:+d} on the first images, {:+d} on all (a near tie '
                      'in the grid; the first is used)'.format(f, s, sh, best))
            m = [v / count for v in sums[(f, s, sh, 'model')]]
            n = [v / count for v in sums[(f, s, sh, 'null')]]
            mg = fits[(f, s, 'model')].gap() if (f, s, 'model') in fits else float('nan')
            ng = fits[(f, s, 'null')].gap() if (f, s, 'null') in fits else float('nan')
            pr = {k: probes[(f, s, k)].r2() if (f, s, k) in probes else float('nan')
                  for k in ('feat', 'res', 'nres')}
            rows.append(dict(flip=f, stage=s, align=sh, channels=shapes[s - 1][0],
                             cells='{}x{}'.format(*shapes[s - 1][1:]), gap=m[0], floor=n[0],
                             map_gap=mg, map_floor=ng, rel_gap=m[1], rel_floor=n[1],
                             probe_feat=pr['feat'], probe_res=pr['res'], probe_null=pr['nres']))
    return rows, shapes


# ---------------------------------------------------------------- data, summary
def load_images(root, n, size, seed=0):
    files = sorted(f for f in os.listdir(root) if f.lower().endswith(('.jpg', '.png')))
    if n and n < len(files):
        files = sorted(random.Random(seed).sample(files, n))
    tf = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(),
                             transforms.Normalize(MEAN, STD)])
    out = []
    for f in files:
        with open(os.path.join(root, f), 'rb') as fh:
            out.append(tf(Image.open(fh).convert('RGB')))
    return out, files


def _ms(xs):
    xs = [x for x in xs if x == x]                 # drop nan
    if not xs:
        return float('nan'), '       -       '
    return st.mean(xs), '{:.4f} ({:.4f})'.format(st.mean(xs), st.stdev(xs) if len(xs) > 1 else 0.0)


def _ratio(a, b):
    if a != a or b != b:
        return float('nan')
    return a / b if b > 0 else float('inf')


def summarize(table, host_name, views_arm, arms, vanilla_arm=None):
    """table: {arm: rows of every seed}. Prints the tables and the pre-specified readings."""
    print('\nFEATURE FLIP GAP, mean (sd) over seeds; ratio = gap / floor (null copy, same alignment)')
    print('{:<17s} {:<4s} {:<5s} {:>5s}  {:<15s} {:<15s} {:>6s}  {:<15s} {:<15s} {:>6s}'.format(
        'arm', 'flip', 'stage', 'align', 'gap', 'floor', 'ratio', 'map gap', 'map floor', 'ratio'))
    agg = {}
    order = ([a for a in ('IMAGENET', 'RANDOM') if a in table]
             + [a for a in arms if a not in ('IMAGENET', 'RANDOM')])
    for arm in order:
        rows = table.get(arm, [])
        for f, _ in FLIPS:
            for s in sorted({r['stage'] for r in rows}):
                rs = [r for r in rows if r['flip'] == f and r['stage'] == s]
                g, gs = _ms([r['gap'] for r in rs])
                fl, fls = _ms([r['floor'] for r in rs])
                mg, mgs = _ms([r['map_gap'] for r in rs])
                mf, mfs = _ms([r['map_floor'] for r in rs])
                agg[(arm, f, s)] = dict(gap=g, floor=fl, map=mg, map_floor=mf, n=len(rs),
                                        pf=_ms([r['probe_feat'] for r in rs])[0],
                                        pres=_ms([r['probe_res'] for r in rs])[0],
                                        pnull=_ms([r['probe_null'] for r in rs])[0])
                print('{:<17s} {:<4s} {:<5d} {:>5s}  {:<15s} {:<15s} {:>6.2f}  {:<15s} {:<15s} {:>6.2f}'.format(
                    arm, f, s, ','.join('%+d' % a for a in sorted({r['align'] for r in rs})),
                    gs, fls, _ratio(g, fl), mgs, mfs, _ratio(mg, mf)))
    print('\nPOSITION PROBE, cross-validated R^2 of a cell\'s signed position along the flipped axis, '
          'mean over seeds')
    print('{:<17s} {:<4s} {:<5s} {:>9s} {:>9s} {:>9s}'.format('arm', 'flip', 'stage', 'features', 'residual', 'null res'))
    for arm in order:
        for f, _ in FLIPS:
            for s in CANDIDATES:
                if (arm, f, s) in agg:
                    a = agg[(arm, f, s)]
                    print('{:<17s} {:<4s} {:<5d} {:>9.3f} {:>9.3f} {:>9.3f}'.format(arm, f, s, a['pf'], a['pres'], a['pnull']))

    print('\nREADING (pre-specified: views-alone arm {}, stages {}, room if gap/floor >= {:g} and '
          'map gap/floor >= {:g})'.format(views_arm, ' and '.join(map(str, CANDIDATES)), RATIO, RATIO))
    if not any(k[0] == views_arm for k in agg):
        print('  no views-alone checkpoints were measured: no reading')
        return
    best = None
    for s in CANDIDATES:
        for f, _ in FLIPS:
            if (views_arm, f, s) not in agg:
                continue
            a = agg[(views_arm, f, s)]
            r, rm = _ratio(a['gap'], a['floor']), _ratio(a['map'], a['map_floor'])
            room = r >= RATIO and rm >= RATIO
            why = 'ROOM' if room else ('a channel map explains it' if r >= RATIO else 'at the grid floor')
            ctx = ['{} {:.4f}'.format(arm, agg[(arm, f, s)]['gap']) for arm in order
                   if arm != views_arm and (arm, f, s) in agg]
            print('  stage {} flip {}: gap/floor {:.2f}, map gap/floor {:.2f} (n = {}) -> {}   [gap of {}]'.format(
                s, f, r, rm, a['n'], why, '; '.join(ctx) or 'no other arms'))
            if room and (best is None or r > best[0]):
                best = (r, s, f)
    if best is None:
        print('VERDICT {}: NO-GO. No candidate stage has room for either flip; a feature pull is '
              'predicted to do nothing on this network.'.format(host_name))
    else:
        print('VERDICT {}: GO. Most room at stage {}, flip {} (gap/floor {:.2f}). There is room for '
              'a pull; whether a pull raises Dice is the training test\'s question.'.format(
                  host_name, best[1], best[2], best[0]))

    flips = KILL_FLIPS.get(host_name, ('h', 'v'))
    print('\nPOSITION READING (pre-specified: views-alone arm, stage {}, signed position claimed only if '
          'residual R^2 >= {:g} and >= {:g} x the null copy\'s)'.format(KILL_STAGE, PROBE_R2, PROBE_X))
    for f in flips:
        a = agg.get((views_arm, f, KILL_STAGE))
        if a is not None:
            ok = a['pres'] >= PROBE_R2 and a['pres'] >= PROBE_X * a['pnull']
            print('  flip {}: residual R^2 {:.3f}, null copy {:.3f}, features {:.3f} -> {}'.format(
                f, a['pres'], a['pnull'], a['pf'], 'signed position in the asymmetry' if ok else 'no position claim'))

    if any(k[0] == 'IMAGENET' for k in agg):
        print('\nORIGIN (pre-specified kill rule: stage {}, flips {}; inherited share = excess of the '
              'ImageNet backbone / excess of {}, excess = map gap - map floor; cancel if >= {:g})'.format(
                  KILL_STAGE, ' and '.join(flips), views_arm, KILL_SHARE))
        keep = []
        for s in CANDIDATES:
            for f, _ in FLIPS:
                a, b = agg.get(('IMAGENET', f, s)), agg.get((views_arm, f, s))
                if a is None or b is None:
                    continue
                ex_in, ex_v = a['map'] - a['map_floor'], b['map'] - b['map_floor']
                share = ex_in / ex_v if ex_v > 0 else float('inf')
                rule = s == KILL_STAGE and f in flips
                verdict = ('inherited' if share >= KILL_SHARE else 'learned in training') if rule else 'context'
                print('  stage {} flip {}: excess ImageNet {:.4f}, views alone {:.4f}; inherited share {:.2f} -> {}'
                      .format(s, f, ex_in, ex_v, share, verdict))
                if rule and share < KILL_SHARE:
                    keep.append(f)
        if not keep:
            print('ORIGIN VERDICT {}: CANCEL the feature pull: the asymmetry it would remove is mostly '
                  'inherited from ImageNet pretraining.'.format(host_name))
        else:
            print('ORIGIN VERDICT {}: BUILD the feature pull for flip{} {}.'.format(
                host_name, 's' if len(keep) > 1 else '', ' and '.join(keep)))
    controls(agg, host_name, vanilla_arm)


def _excess(a):
    return a['map'] - a['map_floor']


def controls(agg, host_name, vanilla_arm):
    """The pre-specified readings of the 14 Dec controls (vanilla arm, random weights), stage 3."""
    s = CTRL_STAGE
    has_rnd = any(k[0] == 'RANDOM' for k in agg)
    has_van = vanilla_arm is not None and any(k[0] == vanilla_arm for k in agg)
    if not (any(k[0] == 'IMAGENET' for k in agg) and (has_rnd or has_van)):
        return
    print('\nCONTROLS (pre-specified 14 Dec 2026; stage {}; excess = map gap - map floor)'.format(s))
    print('{:<5s} {:>9s} {:>9s} {:>9s}  {}'.format('flip', 'ImageNet', 'random', 'vanilla', 'reading'))
    ratio = {}
    for f, _ in FLIPS:
        a_in, a_rnd = agg.get(('IMAGENET', f, s)), agg.get(('RANDOM', f, s))
        a_van = agg.get((vanilla_arm, f, s)) if has_van else None
        if a_in is None:
            continue
        ex_in = _excess(a_in)
        ex_rnd = _excess(a_rnd) if a_rnd else None
        ex_van = _excess(a_van) if a_van else None
        read = []
        if ex_van is not None:
            sh = ex_in / ex_van if ex_van > 0 else float('inf')
            read.append('vanilla share {:.2f} -> {}'.format(
                sh, 'inherited in vanilla' if sh >= CTRL_VANILLA else 'learned in polyp training'))
        if ex_rnd is not None:
            if ex_rnd <= 0:
                read.append('random weights carry no asymmetry -> it is in the pretrained weights')
            else:
                r = ex_in / ex_rnd
                ratio[f] = r
                read.append('pretraining ratio {:.2f} -> {}'.format(r, 'created by pretraining' if r >= CTRL_CREATED
                            else 'reduced by pretraining' if r <= CTRL_REDUCED
                            else 'left as in random weights'))
        print('{:<5s} {:>9.4f} {:>9s} {:>9s}  {}'.format(
            f, ex_in, '%.4f' % ex_rnd if ex_rnd is not None else '-',
            '%.4f' % ex_van if ex_van is not None else '-', '; '.join(read)))
    if 'h' in ratio and 'v' in ratio:
        more = ratio['h'] <= CTRL_HV * ratio['v']
        print('CONTROL VERDICT {}: pretraining ratio h {:.2f}, v {:.2f} -> {}'.format(
            host_name, ratio['h'], ratio['v'],
            'pretraining removed more of the left-right than the upside-down asymmetry' if more
            else 'no left-right / upside-down difference from pretraining'))


# ---------------------------------------------------------------- self-test (CPU)
def selftest():
    """Checks of the measurement itself; no checkpoints needed."""
    torch.manual_seed(0)
    ok = True

    def check(name, cond, detail=''):
        nonlocal ok
        ok &= bool(cond)
        print('{}  {}{}'.format('ok  ' if cond else 'FAIL', name, ('  ' + detail) if detail else ''))

    root = './dataset/TrainDataset/images'
    if os.path.isdir(root):
        imgs352, _ = load_images(root, 4, 352)
        imgs353, _ = load_images(root, 4, 353)
    else:                                          # smooth random images
        imgs352 = [F.avg_pool2d(torch.randn(1, 3, 360, 360), 9, 1)[0, :, :352, :352] for _ in range(4)]
        imgs353 = [F.pad(x[None], (0, 1, 0, 1), mode='replicate')[0] for x in imgs352]
    small = [x[:, :64, :64] for x in imgs352]

    class Toy(nn.Module):
        def __init__(self, first):
            super().__init__()
            self.layer1 = first
            self.layer2 = nn.Sequential(nn.Conv2d(first.out_channels, 8, 3, 1, 1), nn.ReLU())
            self.layer3 = nn.Sequential(nn.Conv2d(8, 8, 5, 1, 2), nn.ReLU())
            self.layer4 = nn.Sequential(nn.Conv2d(8, 8, 3, 1, 1), nn.ReLU())

        def forward(self, x):
            return self.layer4(self.layer3(self.layer2(self.layer1(x))))

    # 1. stride 1, every kernel symmetric: zero gap at the same cell, model = null copy
    toy = symmetrized(symmetrized(Toy(nn.Conv2d(3, 8, 3, 1, 1)).eval(), 3), 2)
    rows, _ = measure(toy, stage_modules(toy, 'toy'), small, 2, 'cpu', map_stages=(1, 2, 3, 4))
    worst = max(max(r['gap'], r['rel_gap'], r['map_gap']) for r in rows)
    check('stride-1 symmetric net: aligned at the same cell, all gaps ~0',
          all(r['align'] == 0 for r in rows) and worst < 1e-3, 'max {:.1e}'.format(worst))
    check('null copy of a symmetric net measures the same as the net',
          all(r['gap'] == r['floor'] and r['rel_gap'] == r['rel_floor'] for r in rows))

    # 2. mirrored filter pairs: a flip swaps channels, so the gap is large and the map gap ~0
    conv = nn.Conv2d(3, 8, 3, 1, 1, bias=False)
    with torch.no_grad():
        k = conv.weight[:4]
        conv.weight[:4] = 0.5 * (k - k.flip(-1)) + 0.15 * (k + k.flip(-1))   # mostly odd kernels
        conv.weight[4:] = conv.weight[:4].flip(-1)          # channel 4+k = mirror of channel k
    pair = Toy(conv).eval()
    pair.layer2, pair.layer3, pair.layer4 = nn.Identity(), nn.Identity(), nn.Identity()
    rows, _ = measure(pair, stage_modules(pair, 'toy'), small, 2, 'cpu', map_stages=(1,))
    r = [r for r in rows if r['flip'] == 'h' and r['stage'] == 1][0]
    check('mirrored pairs, h flip: clear gap, map gap ~0', r['gap'] > 0.05 and r['map_gap'] < 1e-3,
          'gap {:.3f} map gap {:.1e}'.format(r['gap'], r['map_gap']))
    rows, _ = measure(toy, stage_modules(toy, 'toy'), small, 2, 'cpu', map_stages=(1, 2, 3, 4))
    check('stride-1 symmetric net: map gap ~0 at every stage', all(r['map_gap'] < 1e-3 for r in rows),
          ' '.join('%.1e' % r['map_gap'] for r in rows))

    # 3. the PVT-v2 tap returns the four stage maps and never reaches the decoder
    class Wrap(nn.Module):
        def __init__(self, backbone):
            super().__init__()
            self.backbone = backbone

        def forward(self, x):
            self.backbone(x)
            raise RuntimeError('decoder reached')

    from lib.pvtv2 import pvt_v2_b2
    pvt = pvt_v2_b2()
    try:                                           # ImageNet weights if this torch can read them safely
        sd = torch.load('./pretrained_pth/pvt_v2_b2.pth', map_location='cpu', weights_only=True)
        pvt.load_state_dict({k: v for k, v in sd.items() if k in pvt.state_dict()}, strict=False)
        print('     PVT-v2 with its ImageNet weights')
    except Exception as e:                         # missing, or an old pickle: random weights do too
        print('     PVT-v2 with random weights ({})'.format(type(e).__name__))
    w = Wrap(pvt).eval()
    names = stage_modules(w, 'polyppvt')
    tap = StageTap(w, names)
    with torch.no_grad():
        shapes = [tuple(m.shape[1:]) for m in tap(w, imgs352[0][None])]
    tap.remove()
    check('PVT-v2 tap: four stage maps, decoder never run',
          shapes == [(64, 88, 88), (128, 44, 44), (320, 22, 22), (512, 11, 11)], str(shapes))

    # 4. the PVT-v2 grid: symmetric kernels at 352 align one cell over; at 353 at the same cell
    sym = symmetrized(symmetrized(w, 3), 2)
    r352, _ = measure(sym, names, imgs352, 2, 'cpu')
    r353, _ = measure(sym, names, imgs353, 2, 'cpu')
    for f, _ in FLIPS:
        a = [r['align'] for r in r352 if r['flip'] == f]
        b = [r['align'] for r in r353 if r['flip'] == f]
        check('PVT-v2 symmetric, flip {}: alignment -1 cell at 352, same cell at 353'.format(f),
              a == [-1] * 4 and b == [0] * 4, '352 {}  353 {}'.format(a, b))
        g352 = [r['rel_gap'] for r in r352 if r['flip'] == f]
        g353 = [r['rel_gap'] for r in r353 if r['flip'] == f]
        check('PVT-v2 symmetric, flip {}: rel gap smaller at 353 than at 352 (aligned)'.format(f),
              all(x > y for x, y in zip(g352, g353)),
              '352 ' + ' '.join('%.3f' % v for v in g352) + ' | 353 ' + ' '.join('%.3f' % v for v in g353))
        check('PVT-v2 symmetric, flip {}: model = null copy'.format(f),
              all(abs(r['gap'] - r['floor']) < 1e-6 for r in r352 if r['flip'] == f))

    # 5. the position probe: an explicit x-coordinate channel is found in the h residual and in the
    #    features, but not in the v residual; a symmetric net's residual carries no position
    class CoordCat(nn.Module):
        def forward(self, x):
            n, _, h, w_ = x.shape
            xs = torch.linspace(-1, 1, w_, device=x.device).view(1, 1, 1, w_).expand(n, 1, h, w_)
            return torch.cat([x, xs], 1)

    coord = symmetrized(symmetrized(Toy(nn.Conv2d(3, 8, 3, 1, 1)).eval(), 3), 2)
    coord.layer2, coord.layer3, coord.layer4 = CoordCat(), nn.Identity(), nn.Identity()
    rows, _ = measure(coord, stage_modules(coord, 'toy'), small, 2, 'cpu', map_stages=(2,))
    rh = [r for r in rows if r['flip'] == 'h' and r['stage'] == 2][0]
    rv = [r for r in rows if r['flip'] == 'v' and r['stage'] == 2][0]
    check('position probe: x coordinate found in the h residual and features, not in the v residual',
          rh['probe_res'] > 0.99 and rh['probe_feat'] > 0.99 and rv['probe_res'] < 0.1,
          'h res {:.3f} feat {:.3f} | v res {:.3f}'.format(rh['probe_res'], rh['probe_feat'], rv['probe_res']))
    rows, _ = measure(toy, stage_modules(toy, 'toy'), small, 2, 'cpu', map_stages=(2, 3))
    pr = [r['probe_res'] for r in rows if r['stage'] in (2, 3)]
    check('position probe: no signed position in the residual of a symmetric net', all(p < 0.1 for p in pr),
          ' '.join('%.3f' % p for p in pr))

    # 6. the unsymmetrized weights: real gaps above the grid floor
    rows, _ = measure(w, names, imgs352, 2, 'cpu')
    check('PVT-v2, kernels as they are: gap above its floor at every stage and flip',
          all(r['gap'] > r['floor'] for r in rows),
          ' '.join('{}{} {:.3f}/{:.3f}'.format(r['flip'], r['stage'], r['gap'], r['floor']) for r in rows))
    # 7. random weights: every tensor redrawn, layers without an initialiser named, batch norm re-estimated
    class Scale(nn.Module):
        def __init__(self):
            super().__init__()
            self.g = nn.Parameter(torch.ones(8, 1, 1))

        def forward(self, x):
            return x * self.g

    net = Toy(nn.Conv2d(3, 8, 3, 1, 1))
    net.layer2 = nn.Sequential(nn.Conv2d(8, 8, 3, 1, 1), nn.BatchNorm2d(8), Scale(), nn.ReLU())
    with torch.no_grad():
        net.layer2[1].running_mean.fill_(5.0)
    before = {n: p.clone() for n, p in net.named_parameters()}
    fb = randomize(net, RANDOM_SEED0 + 1)
    changed = [n for n, p in net.named_parameters()
               if not torch.equal(p, before[n]) or n.endswith('.bias') or 'layer2.1' in n]
    check('randomize: every weight redrawn, the layer without an initialiser named',
          len(changed) == len(before) and fb == ['layer2.2.g'], 'fallback {}'.format(fb))
    a1 = [p.clone() for p in net.parameters()]
    randomize(net, RANDOM_SEED0 + 1)
    check('randomize: the same seed gives the same weights', all(torch.equal(x, y) for x, y in zip(a1, net.parameters())))
    nbn = calibrate_bn(net, small, 2, 'cpu')
    bn = net.layer2[1]
    check('calibrate_bn: statistics re-estimated on the images, network left in eval mode',
          nbn == 1 and abs(float(bn.running_mean.abs().max())) < 5.0 and float(bn.running_var.min()) > 0
          and not net.training and bn.momentum == 0.1)

    # 8. the control readings, on made-up excesses (map floor 0)
    import contextlib
    import io

    def fake(ex):
        return dict(map=ex, map_floor=0.0)

    agg = {('IMAGENET', 'h', 3): fake(0.20), ('IMAGENET', 'v', 3): fake(0.40),
           ('RANDOM', 'h', 3): fake(0.40), ('RANDOM', 'v', 3): fake(0.40),
           ('VAN', 'h', 3): fake(0.22), ('VAN', 'v', 3): fake(0.80)}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        controls(agg, 'toy', 'VAN')
    out = buf.getvalue()
    check('controls: inherited / learned, reduced / left, and the left-right verdict read as specified',
          'vanilla share 0.91 -> inherited in vanilla' in out and 'vanilla share 0.50 -> learned in polyp training' in out
          and 'pretraining ratio 0.50 -> reduced by pretraining' in out
          and 'pretraining ratio 1.00 -> left as in random weights' in out
          and 'removed more of the left-right' in out, out.strip().splitlines()[-1])

    print('SELFTEST', 'PASSED' if ok else 'FAILED')
    return ok


# ---------------------------------------------------------------- main
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--host', type=str, default='polyppvt')
    parser.add_argument('--host_root', type=str, default=None)
    parser.add_argument('--arms', nargs='+', default=None, help='default: vanilla, views alone, FCT of --host')
    parser.add_argument('--views_arm', type=str, default=None, help='default: S3 / PRANETV2_S3')
    parser.add_argument('--seeds', nargs='+', type=int, default=[1, 2, 3, 4, 5, 6])
    parser.add_argument('--model_root', type=str, default='./model_pth')
    parser.add_argument('--images', type=str, default='./dataset/TrainDataset/images',
                        help='training (or validation) images; never the test sets')
    parser.add_argument('--n_images', type=int, default=200)
    parser.add_argument('--size', type=int, default=352)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--stages', nargs='+', default=None, help='module names of the stages (default: found)')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--out', type=str, default='', help='TSV file; rows are appended')
    parser.add_argument('--imagenet', action='store_true',
                        help='also measure the network as built (untouched ImageNet backbone), as arm IMAGENET')
    parser.add_argument('--random', type=int, default=0, metavar='N',
                        help='also measure the network with N random initialisations, as arm RANDOM')
    parser.add_argument('--selftest', action='store_true')
    opt = parser.parse_args()

    if opt.selftest:
        sys.exit(0 if selftest() else 1)

    from hosts import get_host
    from Test_maps import resolve_checkpoint
    host = get_host(opt.host, opt.host_root)
    views_arm = opt.views_arm or VIEWS.get(opt.host)
    vanilla_arm = VANILLA.get(opt.host)
    arms = opt.arms or ([vanilla_arm, views_arm] if (opt.imagenet or opt.random) else ARMS.get(opt.host))
    if not arms or None in arms:
        sys.exit('pass --arms (and --views_arm) for host ' + opt.host)
    header = ('host\trun\tarm\tseed\tflip\tstage\tchannels\tcells\talign\tgap\tfloor\tmap_gap\t'
              'map_floor\trel_gap\trel_floor\tprobe_feat\tprobe_res\tprobe_null\tn_images\tsize')
    if opt.out and os.path.isfile(opt.out):
        with open(opt.out) as fh:
            if fh.readline().rstrip('\n') != header:
                sys.exit('{} has other columns (an older version of this script); pass a new --out'.format(opt.out))
    images, files = load_images(opt.images, opt.n_images, opt.size)
    print('== host {} | {} images from {} at {} | arms {}{}{} | seeds {} | device {}'.format(
        opt.host, len(images), opt.images, opt.size, 'IMAGENET ' if opt.imagenet else '',
        'RANDOM x{} '.format(opt.random) if opt.random else '', ' '.join(arms),
        ' '.join(map(str, opt.seeds)), opt.device))

    jobs = [('IMAGENET', 0)] if opt.imagenet else []
    jobs += [('RANDOM', k) for k in range(1, opt.random + 1)]
    jobs += [(arm, seed) for arm in arms for seed in opt.seeds]
    table, lines = {}, []
    for arm, seed in jobs:
        model = host.build()
        if arm == 'IMAGENET':                      # as built: ImageNet backbone, no checkpoint
            run, ck = 'IMAGENET', 'no checkpoint: the ImageNet backbone as built'
        elif arm == 'RANDOM':                      # same architecture, every weight redrawn
            fb = randomize(model, RANDOM_SEED0 + seed)
            model.to(opt.device)
            nbn = calibrate_bn(model, images, opt.batch, opt.device)
            run = 'RANDOM_r{}'.format(seed)
            ck = 'random weights, torch seed {}; {} batch-norm layers re-estimated; default init missing for: {}'.format(
                RANDOM_SEED0 + seed, nbn, ', '.join(fb) or 'none')
        else:
            run = '{}_s{}'.format(arm, seed)
            d = os.path.join(opt.model_root, run)
            if not os.path.isdir(d):
                print('!! {}: no {} -- skipped'.format(run, d))
                continue
            ck = resolve_checkpoint(d)
            model.load_state_dict(torch.load(ck, map_location='cpu'))
        model.to(opt.device).eval()
        names = opt.stages or stage_modules(model, opt.host)
        rows, _ = measure(model, names, images, opt.batch, opt.device)
        table.setdefault(arm, []).extend(rows)
        print('-- {} ({}) stages {}'.format(run, ck, ', '.join(names)))
        for r in rows:
            print('   {} stage {} {:>4d}ch {:<7s} align {:+d}  gap {:.4f} floor {:.4f}  map {:.4f}/{:.4f}  '
                  'rel {:.4f}/{:.4f}  probe R2 feat {:.3f} res {:.3f} null {:.3f}'.format(
                      r['flip'], r['stage'], r['channels'], r['cells'], r['align'], r['gap'], r['floor'],
                      r['map_gap'], r['map_floor'], r['rel_gap'], r['rel_floor'],
                      r['probe_feat'], r['probe_res'], r['probe_null']))
            lines.append('\t'.join(str(v) for v in [
                opt.host, run, arm, seed, r['flip'], r['stage'], r['channels'], r['cells'], r['align'],
                '%.5f' % r['gap'], '%.5f' % r['floor'], '%.5f' % r['map_gap'], '%.5f' % r['map_floor'],
                '%.5f' % r['rel_gap'], '%.5f' % r['rel_floor'], '%.5f' % r['probe_feat'],
                '%.5f' % r['probe_res'], '%.5f' % r['probe_null'], len(images), opt.size]))
        del model
        if opt.device.startswith('cuda'):
            torch.cuda.empty_cache()

    summarize(table, opt.host, views_arm, arms, vanilla_arm)
    if opt.out and lines:
        new = not os.path.isfile(opt.out)
        with open(opt.out, 'a') as fh:
            fh.write(('' if not new else header + '\n') + '\n'.join(lines) + '\n')

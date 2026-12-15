"""Polyp-PVT trained on WHOLE IMAGES with the orientation-symmetry augmentation
removed, so that flip-consistency training (FCT) can be measured against a
baseline that does not already contain the symmetry it exploits.

WHY THIS FILE EXISTS
--------------------
On the patch-refinement side of this project the ladder was:

    A  orientation aug OFF, no FCT
    B  orientation aug OFF, FCT consistency-only

This script is the whole-image analogue, so the two settings can be compared
directly and the question "are patches or full images more suitable for
FCT?" can be answered with the same ladder on both sides.

WHAT WAS REMOVED, AND WHY
-------------------------
The stock repo has TWO independent sources of augmentation. Only one of them
clashes with FCT.

1. ORIENTATION (utils/dataloader.py, gated on `augmentations == 'True'`):
      RandomRotation(90), RandomVerticalFlip(0.5), RandomHorizontalFlip(0.5)
   This is exactly the symmetry group FCT constrains. It CLASHES and is
   removed here: this script hard-wires the loader to
   the no-augmentation branch and does not expose a flag to re-enable it.

   Worth knowing: in the stock Train.py this augmentation is ALREADY OFF by
   accident. `--augmentation` is declared with `default=False` (a Python bool)
   while the loader tests `if self.augmentations == 'True'` (a string). The
   bool never equals the string, so the default run trains with no flips and
   no rotations. Passing `--augmentation True` on the command line DOES turn
   it on, because argparse hands through the string "True". So the published
   default is already orientation-free; this file makes that explicit and
   unable to drift.

   Also note the stock transform is RandomRotation(90), which in torchvision
   means a uniform random angle in [-90, +90] degrees -- not a 90-degree step.
   That trains continuous rotation invariance, a strictly larger group than
   the flips FCT works with.

2. MULTI-SCALE (Train.py, `size_rates = [0.75, 1, 1.25]`):
   Each batch is run at three scales with a backward pass each. This is NOT
   gated by --augmentation and is always on in the stock recipe. It acts on
   the SCALE axis, which is orthogonal to the flip/rotation symmetry that
   FCT targets, so it does NOT clash and is KEPT ON by default. It is
   exposed as `--multiscale 0|1` so it can be ablated separately -- turning it
   off changes the recipe substantially and will lower the baseline, so keep
   it on unless scale is the thing being studied.

COST AND MEMORY
---------------
Multi-scale already costs 3 forward/backward passes per batch. FCT adds two
more forwards. To keep that from compounding to 9, the consistency term is
computed only at `rate == 1` (the canonical scale), so per-step cost is about
1.6x the baseline rather than 3x.

STOCHASTIC DEPTH: pvt_v2_b2 is built with drop_path_rate=0.1, so each forward
in train() mode samples an independent depth mask. Pass --drop_path 0 for any
FCT run (and the same value on the no-FCT arm) or the consistency term mostly
measures that noise. See the flag's help text.

MEMORY is the binding constraint, not time. An FCT forward keeps its autograd
graph alive until backward, so peak memory scales with the NUMBER OF LIVE
GRAPHS, not the number of passes.

--fct_mode seq (the default) removes that problem. Each view is backwarded as
soon as it is computed, accumulating into .grad, so exactly ONE graph is alive
at any moment and peak memory is essentially the no-FCT baseline: if arm A
fits, arm B fits. The cost is that the consistency target must be DETACHED --
gradients flow only into the flipped branch, pulling it toward the original
rather than pulling both together.

That stop-gradient is the standard formulation in consistency training (the
Pi-model, Mean Teacher and FixMatch all detach the target) and it avoids the
degenerate pressure to collapse both branches toward a constant. It is, however,
NOT identical to the patch-side arm B, which used the coupled form. If memory
allows, --fct_mode joint reproduces that exactly; if it does not, report which
mode was used, because the two are different estimators of the same idea.

If even seq mode OOMs, the baseline itself is too big for the card. Lower
--batchsize on BOTH arms, and only then consider the knobs below:

    1. --amp 1        mixed precision; roughly halves activation memory
    2. --batchsize 8  changes the recipe, so apply it to both arms
    3. --fct_vflip 0  horizontal flip only; halves the FCT time cost
    4. --fct_sub 8    LAST resort, see the caveat below

--fct_sub caveat 1: it also breaks --fct_sync_rng. DropPath draws a mask of
shape (batch,1,1,1) per block, so a sliced batch draws a different NUMBER of
randoms and the views no longer share a mask even with the RNG restored.

--fct_sub caveat 2: the decoder contains BatchNorm, and in train() mode BN
normalises using the CURRENT batch's statistics. Slicing images[:n] for the
flipped forwards means they are normalised over n samples while the target
p_o was normalised over the full batch, so the MSE picks up a BN-statistics
mismatch on top of the flip difference. (Flipping itself is safe: a spatial
flip permutes H and W and leaves per-channel statistics identical.) Prefer
--amp and --fct_vflip first; reach for --fct_sub only if those are not enough,
and keep n as large as possible.

USAGE
-----
  arm A (no-aug baseline):
    python Train_noaug.py --train_save ./model_pth/PolypPVT_noaug/
  arm B/C (no-aug + FCT, consistency-only):
    python Train_noaug.py --fct 1 --fct_weight 0.5 --train_save ./model_pth/PolypPVT_noaug_fct/

Then save the maps with Test_maps.py and score them with eval_dice.py.

FCT v2 (seq mode only; every default keeps the v1 behaviour above)
-----------------------------------------------------------------
  --fct_sup 1         also supervise each flipped view with structure_loss;
                      all views weighted 1/n_views
  --fct_loss bce      soft BCE on logits instead of sigmoid-MSE (no saturation)
  --fct_weit 1        weight the consistency by the structure_loss boundary
                      weight (1..6), normalised per image
  --fct_all_scales 1  flipped views at every multi-scale rate, not only rate 1
  --grad_diag N       every N batches log |g_cons|/|g_sup| and their cosine
See run_fct_v2.sh for the arms, and flip_gap.py for the equivariance check.

OTHER MODELS (--host)
---------------------
  --host pranetv2|asgnet|sam2unet --host_root <clone> trains PraNet-V2, ASGNet or
  SAM2-UNet in place of Polyp-PVT, with that paper's own loss; everything FCT does is
  unchanged. See hosts.py, setup_hosts.sh and the host stages of run_1288.sh.
"""
import os
import copy
import argparse
import logging
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
from torch.autograd import Variable
from torch.cuda.amp import autocast, GradScaler

from hosts import HOSTS, get_host, structure_loss, _boundary_weight
from lib.per_image_loss import structure_loss_fgbg_per_image
from utils.dataloader import get_loader, test_dataset
from utils.utils import clip_gradient, adjust_lr, AvgMeter

TESTSETS = ['CVC-300', 'CVC-ClinicDB', 'Kvasir', 'CVC-ColonDB', 'ETIS-LaribPolypDB']
HOST = get_host('polyppvt')         # the model being trained; set from --host below


# ---------------------------------------------------------------- FCT pieces
def _hflip(t):
    return torch.flip(t, dims=[-1])


def _vflip(t):
    return torch.flip(t, dims=[-2])


def _rng_snapshot():
    st = (torch.get_rng_state(),)
    if torch.cuda.is_available():
        st = st + (torch.cuda.get_rng_state_all(),)
    return st


def _rng_restore(st):
    torch.set_rng_state(st[0])
    if len(st) > 1:
        torch.cuda.set_rng_state_all(st[1])


def _prob(model, x):
    """Inference-equivalent probability map: sigmoid of the host's prediction, P1 + P2.

    Test.py predicts with `P1 + P2`, so the consistency term is applied to the
    quantity the model is scored on. Constraining anything else would be
    constraining a signal that never reaches the output.
    """
    return torch.sigmoid(HOST.logit(HOST.heads(model(x))))


def flip_consistency(model, images, p_o, use_vflip=True, rng0=None):
    """Consistency-only FCT: the flipped views are NEVER supervised by the GT.

    This mirrors `fct_supervise_flips=False` on the patch side, and the
    distinction is load-bearing. If the flipped views received GT supervision
    they would simply BE flip augmentation, reintroduced through the loss --
    and the arm would silently collapse back into the augmented baseline this
    file exists to remove. Here the flips contribute the consistency signal
    and nothing else.

    `p_o` is the ALREADY-COMPUTED sigmoid(P1+P2) of the unflipped batch,
    passed in rather than recomputed. Recomputing it would run a second
    forward pass over the same input and hold a second autograd graph alive
    until backward -- pure waste, and enough on its own to OOM at batch 16.
    """
    cons = F.mse_loss(_hflip(_prob(model, _hflip(images))), p_o)
    if use_vflip:
        if rng0 is not None:
            _rng_restore(rng0)
        cons = 0.5 * (cons + F.mse_loss(_vflip(_prob(model, _vflip(images))), p_o))
    return cons


def _per_pixel_consistency(z_f, z_o, p_o, loss, gate=None, y=None):
    """Per-pixel disagreement between a flipped-back view and the upright target.

    z_f  prediction logits (P1+P2) of the flipped view, already flipped back (has grad)
    z_o  detached logits of the upright view
    p_o  detached sigmoid(z_o)
    gate, y  optional (--fct_weit 7): where gate = 0 the upright mask is wrong,
         and the target there is the binarised label y instead of p_o. A weight
         only scales the pull toward the target; it cannot change its direction.

    mse  (sigmoid(z_f) - p_o)^2. Its gradient carries a sigmoid'(z_f) factor,
         so confident pixels -- including confidently WRONG ones -- get almost
         none.
    bce  soft BCE on logits, BCE(z_f, p_o). Gradient w.r.t. z_f is exactly
         sigmoid(z_f) - p_o, the same form as the BCE term of structure_loss,
         with no saturation. Returns (loss, disagreement), where disagreement =
         BCE(z_f, p_o) - BCE(z_o, p_o) is the KL part (the raw BCE never falls
         below the entropy of p_o, so it looks stuck in the log).
    """
    t = p_o if gate is None else gate * p_o + (1.0 - gate) * y
    if loss == 'mse':
        per = (torch.sigmoid(z_f.float()) - t.float()) ** 2
        return per, per.detach()
    per = F.binary_cross_entropy_with_logits(z_f.float(), t.float(), reduction='none')
    ent = F.binary_cross_entropy_with_logits(z_o.float(), p_o.float(), reduction='none')
    if gate is not None:
        ent = gate * ent                       # a 0/1 label target has zero entropy
    return per, (per.detach() - ent)


def _reduce(per, weit, eps=0.0):
    """Mean over pixels, optionally weighted per image like structure_loss."""
    if weit is None:
        return per.mean()
    return ((weit * per).sum(dim=(2, 3)) / (weit.sum(dim=(2, 3)) + eps)).mean()


def _wsum_reduce(per, w, denom):
    """Per image sum(w * per) / denom, then the batch mean. denom is per image."""
    return ((w * per).sum(dim=(2, 3)) / denom).mean()


def _error_weight(p_o, mask):
    """Per-pixel trust in the upright target: 1 - |p_o - y|.

    1 where the upright prediction already matches the label, 0 where it is
    completely wrong. The flipped views are then pulled toward the upright
    prediction only where that prediction is right; where it is wrong they
    are left to the supervised loss.
    """
    return (1.0 - (p_o - mask).abs()).clamp_(min=0.0)


def _flat_grad(model):
    return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).detach().float().reshape(-1)
                      for p in model.parameters()])


def _parts(k, batchsize, images, gts, extra):
    """The batch as parts for --accum k; with k <= 1, one part: the batch itself.
    A full batch runs as k parts. A shorter one (the last batch of an epoch) runs as
    the fewest parts no bigger than a full batch's, so it fits the same memory without
    being cut into single images, which batch norm cannot train on."""
    if k > 1:
        size = -(-batchsize // k)                  # a full batch's part, rounded up
        k = min(k, -(-images.shape[0] // size))    # parts this batch needs at that size
    if k <= 1:
        return [(images, gts, extra)]
    split = [t.tensor_split(k) for t in [images, gts] + extra]
    return [(p[0], p[1], list(p[2:])) for p in zip(*split) if p[0].shape[0]]


def _fct_v2(opt):
    """True when any v2 option is set; otherwise the v1 code path runs unchanged."""
    return bool(opt.fct) and bool(opt.fct_sup or opt.fct_loss != 'mse' or opt.fct_weit
                                  or opt.fct_all_scales or opt.grad_diag)


@torch.no_grad()
def _ema_update(ema, model, decay, step):
    """Weight EMA. The decay ramps as min(decay, (1+t)/(10+t)), so the average
    is not dominated by the random initial weights in the first epochs.
    BatchNorm running statistics are copied from the live model."""
    d = min(decay, (1.0 + step) / (10.0 + step))
    for e, p in zip(ema.parameters(), model.parameters()):
        e.mul_(d).add_(p.detach(), alpha=1.0 - d)
    for e, b in zip(ema.buffers(), model.buffers()):
        e.copy_(b)


# ---------------------------------------------------------------- evaluation
def test(model, path, dataset):
    """The stock evaluation; the prediction is the host's (P1 + P2 for Polyp-PVT)."""
    data_path = os.path.join(path, dataset)
    image_root = '{}/images/'.format(data_path)
    gt_root = '{}/masks/'.format(data_path)
    model.eval()
    num1 = len(os.listdir(gt_root))
    test_loader = test_dataset(image_root, gt_root, 352)
    DSC = 0.0
    for i in range(num1):
        image, gt, name = test_loader.load_data()
        gt = np.asarray(gt, np.float32)
        gt /= (gt.max() + 1e-8)
        image = image.cuda()

        res = HOST.logit(HOST.heads(model(image)))
        res = F.upsample(res, size=gt.shape, mode='bilinear', align_corners=False)
        res = res.sigmoid().data.cpu().numpy().squeeze()
        res = (res - res.min()) / (res.max() - res.min() + 1e-8)
        target = np.array(gt)
        smooth = 1
        input_flat = np.reshape(res, (-1))
        target_flat = np.reshape(target, (-1))
        intersection = (input_flat * target_flat)
        dice = float('{:.4f}'.format(
            (2 * intersection.sum() + smooth) / (res.sum() + target.sum() + smooth)))
        DSC += dice
    return DSC / num1


def evaluate_all(model, test_root, val_path=None):
    """Score the five benchmark sets and return (per-set dict, selection score).

    By default (--val_path '') the selection score is the mean of the five
    test sets, the rule of every reported run. When --val_path names an
    existing folder (images/ + masks/), the best checkpoint is selected on that
    folder instead. run_1288.sh still refuses to run if dataset/TestDataset/test
    exists.
    """
    scores = {}
    if not val_path:
        for name in TESTSETS:
            scores[name] = test(model, test_root, name)
    if val_path:
        # score the validation set directly (images/ and masks/ inside val_path)
        image_root = os.path.join(val_path, 'images') + '/'
        gt_root    = os.path.join(val_path, 'masks')  + '/'
        if not os.path.isdir(gt_root):
            gt_root = os.path.join(val_path, 'gt') + '/'
        model.eval()
        loader = test_dataset(image_root, gt_root, 352)
        num = loader.size
        if not num or len(loader.gts) != num:
            raise RuntimeError('Empty or unpaired validation dataset')
        dsc = 0.0
        for _ in range(num):
            image, gt, _ = loader.load_data()
            gt = np.asarray(gt, np.float32)
            gt /= (gt.max() + 1e-8)
            image = image.cuda()
            with torch.no_grad():
                res = HOST.logit(HOST.heads(model(image)))
                res = F.upsample(res, size=gt.shape, mode='bilinear', align_corners=False)
                res = res.sigmoid().cpu().numpy().squeeze()
            res = (res - res.min()) / (res.max() - res.min() + 1e-8)
            smooth = 1
            inp = res.reshape(-1); tgt = gt.reshape(-1)
            dsc += float('{:.4f}'.format((2*(inp*tgt).sum()+smooth)/(inp.sum()+tgt.sum()+smooth)))
        return scores, dsc / num
    return scores, sum(scores.values()) / len(scores)


# ---------------------------------------------------------------- train loop
def _flip_probs(model, images, opt, rng0):
    """The flipped views' probabilities for --fct_up, flipped back to the upright frame.

    They come from forward passes without gradients, run BEFORE the upright forward:
    then no autograd graph is alive meanwhile, and FCT's peak memory stays that of
    one view (run after it, they would sit on top of the whole upright graph). The
    passes get the same depth mask as the ones that follow (rng0, restored again at
    the end for the upright forward), and batch-norm running statistics are frozen
    during them, so they leave no trace in the model.
    """
    flips = [_hflip, _vflip] if opt.fct_vflip else [_hflip]
    n = images.shape[0] if opt.fct_sub <= 0 else min(opt.fct_sub, images.shape[0])
    bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    moms = [m.momentum for m in bns]
    for m in bns:
        m.momentum = 0.0
    probs = []
    with torch.no_grad():
        for f in flips:
            if rng0 is not None:
                _rng_restore(rng0)
            with autocast(enabled=bool(opt.amp)), HOST.view(model, f):
                out_k = HOST.heads(model(f(images[:n])))
            probs.append(torch.sigmoid(HOST.logit([f(h) for h in out_k]).float()))
    for m, mom in zip(bns, moms):
        m.momentum = mom
    if rng0 is not None:
        _rng_restore(rng0)
    return probs


def _fct_v2_step(model, images, gts, heads, loss, lam, rng0, opt, state,
                 cons_record, _bw, unit_rate, extra=(), flip_probs=None):
    """One FCT step with the v2 options (seq mode only).

    `heads` are the upright view's output maps (P1, P2 for Polyp-PVT) and `loss`
    their supervised loss; the prediction is HOST.logit(heads). `extra` holds any
    further targets the host's loss takes (ASGNet's edges), in the upright frame.

    Views: upright + h (+ v). For each flipped view:
      * --fct_sup 1   it is ALSO supervised: the host's loss (structure_loss of P1
                      and P2) on its flipped-back heads. Every view's supervised term is
                      weighted 1/n_views, so the total supervised scale equals
                      one view. This is deterministic flip augmentation; the
                      consistency term is what comes on top of it.
      * lam > 0       consistency of its flipped-back logits against the
                      DETACHED upright prediction, per --fct_loss, optionally
                      weighted by the structure_loss boundary weight
                      (--fct_weit 1). lam is split evenly over the flipped views.
      * --fct_up 1    the upright view also learns from the flips: where the
                      flipped view closest to the label beats the upright view,
                      the upright logits are pulled toward that flip's detached
                      probability (`flip_probs`, from _flip_probs before the
                      upright forward), with the weight of one flip's term.

    The upright graph is freed before any flipped forward, so one graph is alive
    at a time, as in the v1 seq mode. Returns the supervised loss averaged over
    the views (for logging).
    """
    flips = [_hflip, _vflip] if opt.fct_vflip else [_hflip]
    n_views = 1 + len(flips)
    sup_w = 1.0 / n_views if opt.fct_sup else 1.0
    n = images.shape[0] if opt.fct_sub <= 0 else min(opt.fct_sub, images.shape[0])

    z_up = HOST.logit(heads)                   # the upright prediction, with gradient
    z_o = z_up.detach().float()[:n]
    p_o = torch.sigmoid(z_o)
    eps = 0.0
    yb = (gts[:n].float() > 0.5).float()
    gate_o = ((p_o > 0.5).float() == yb).float()      # 1 where the upright mask is right
    hw = float(p_o.shape[-2] * p_o.shape[-1])
    if opt.fct_weit == 1:
        weit = _boundary_weight(gts[:n].float())
    elif opt.fct_weit == 2:
        weit, eps = _error_weight(p_o, gts[:n].float()), 1e-6
    else:
        weit = None
    up_loss = None
    if opt.fct_up and lam > 0 and flips:
        # The upright view learns from the flips. Where the flipped view closest to the
        # label is closer than the upright view, the upright logits are pulled toward that
        # flip's detached probability, so this pull, too, only ever moves toward the label.
        # The flips' probabilities were computed by _flip_probs before the upright forward.
        if flip_probs is None:
            flip_probs = _flip_probs(model, images, opt, rng0)
        e_o = (p_o - yb).abs()
        best_e, best_p = e_o, p_o
        for p_k in flip_probs:
            e_k = (p_k - yb).abs()
            best_p = torch.where(e_k < best_e, p_k, best_p)
            best_e = torch.minimum(e_k, best_e)
        gate_up = (best_e < e_o).float()
        per_up = F.binary_cross_entropy_with_logits(z_up[:n].float(), best_p, reduction='none')
        up_loss = _wsum_reduce(per_up, gate_up, hw)
        frac = float(gate_up.mean())           # share of upright pixels a flip beats
        state['up_frac'] = frac if state.get('up_frac') is None else 0.98 * state['up_frac'] + 0.02 * frac
    # With --fct_up the upright term rides on this backward, so --grad_diag counts it
    # as supervised gradient.
    _bw(sup_w * loss if up_loss is None else sup_w * loss + (lam / len(flips)) * up_loss)
    sup_sum = float(loss.detach())             # the upright graph is freed now

    diag = (opt.grad_diag > 0 and unit_rate and lam > 0
            and state['iter'] % opt.grad_diag == 0)
    if not opt.fct_sup and lam <= 0:
        flips = []                             # nothing to train on the flips (warmup step 0)
    g_cons = None
    cons_sum, cons_n = 0.0, 0
    lead_sum = wl_sum = 0.0
    # --fct_pair_weight: each flipped view is also pulled toward the OTHER flipped view's detached
    # probability (from _flip_probs, same weights and depth mask), so h and v learn from each other
    # as well as from the upright view. Warmed up with lam.
    lam_p = (getattr(opt, 'fct_pair_weight', 0.0) * lam / opt.fct_weight
             if getattr(opt, 'fct_pair_weight', 0.0) > 0 and opt.fct_weight > 0 and len(flips) == 2 else 0.0)
    if lam_p > 0 and flip_probs is None:
        flip_probs = _flip_probs(model, images, opt, rng0)
    for vi, f in enumerate(flips):
        if rng0 is not None:
            _rng_restore(rng0)                 # same depth mask as the upright view
        with autocast(enabled=bool(opt.amp)), HOST.view(model, f):
            heads_f = [f(h) for h in HOST.heads(model(f(images[:n])))]   # back to the upright frame
            sup_f = None
            if opt.fct_sup:
                sup_f = HOST.sup_loss(heads_f, gts[:n], *[e[:n] for e in extra])
        cons_f = None
        if lam > 0 and opt.fct_flip_pull:              # --fct_flip_pull 0: no pull on this view
            z_f = HOST.logit(heads_f)
            fix = (gate_o, yb) if opt.fct_weit == 7 else (None, None)
            per, dis = _per_pixel_consistency(z_f, z_o, p_o, opt.fct_loss, *fix)
            if getattr(opt, 'fct_focal', 0.0) > 0:
                # focal consistency: each pixel's pull scaled by |p_f - p_o|^gamma (detached), divided
                # by its per-image mean, so the total stays the same and moves to the disagreeing pixels
                d = (torch.sigmoid(z_f.detach().float()) - p_o).abs().pow(opt.fct_focal)
                q = d / d.mean(dim=(2, 3), keepdim=True).clamp(min=1e-12)
                per, dis = per * q, dis * q
            if opt.fct_weit in (3, 4, 5, 6, 7, 8):
                if opt.fct_weit == 3:          # error gate, all pixels in the divisor
                    w_v, den = gate_o, hw
                elif opt.fct_weit in (6, 7):   # wrong pixels: 1 + p_o on missed polyp, 1 - p_o on false positives
                    w_v = gate_o + (1.0 - gate_o) * (1.0 + (2.0 * yb - 1.0) * p_o)
                    den = hw
                elif opt.fct_weit == 4:        # boundary weight on the gate, divisor sum(b)
                    b = _boundary_weight(gts[:n].float())
                    w_v, den = b * gate_o, b.sum(dim=(2, 3))
                elif opt.fct_weit == 8:        # lag-or-margin
                    # The pull on this view toward the label is w * (e_f - e_o), e = |p - y|.
                    # Where the view lags the upright (e_f >= e_o) the pull helps: w = 1, as in
                    # mode 0. Where it leads, the pull moves it away from the label, so it is
                    # kept only as much as the upright is confidently right, 1 - a e_o. The
                    # default a = 2 (--fct_lm_a) makes that the upright's margin, 0 exactly where
                    # the upright turns wrong; other values are for the sweep. w is never above 1.
                    p_f = torch.sigmoid(z_f.detach().float())
                    e_o, e_f = (p_o - yb).abs(), (p_f - yb).abs()
                    w_v = torch.where(e_f >= e_o, torch.ones_like(e_o),
                                      (1.0 - opt.fct_lm_a * e_o).clamp(min=0.0))
                    den = hw
                    lead = (e_f < e_o).float()     # this view beats the upright
                    lead_sum = lead_sum + lead.mean()
                    wl_sum = wl_sum + (lead * (1.0 - gate_o)).mean()   # ... and the upright is wrong
                else:                          # relative gate: upright closer to y than this view
                    p_f = torch.sigmoid(z_f.detach().float())
                    w_v = ((p_o - yb).abs() < (p_f - yb).abs()).float()
                    den = hw
                cons_f = _wsum_reduce(per, w_v, den)
                cons_sum += float(_wsum_reduce(dis, w_v, den))
            else:
                cons_f = _reduce(per, weit, eps)
                cons_sum += float(_reduce(dis, weit, eps))
            if lam_p > 0:
                # pull toward the other flipped view, with the same weight as the pull toward the
                # upright view, the other view in the upright's place (lag-or-margin: 1 where this
                # view lags it, max(0, 1 - a e_k) where it leads; --fct_weit 0: 1 everywhere)
                p_k = flip_probs[1 - vi]
                p_f = torch.sigmoid(z_f.detach().float())
                e_f, e_k = (p_f - yb).abs(), (p_k - yb).abs()
                w_p = (torch.where(e_f >= e_k, torch.ones_like(e_k), (1.0 - opt.fct_lm_a * e_k).clamp(min=0.0))
                       if opt.fct_weit == 8 else torch.ones_like(e_k))
                per_p = F.binary_cross_entropy_with_logits(z_f.float(), p_k, reduction='none')
                pair_f = _wsum_reduce(per_p, w_p, hw)
                cons_f = cons_f + (lam_p / lam) * pair_f
                v = float(pair_f.detach())
                state['pair'] = v if state.get('pair') is None else 0.98 * state['pair'] + 0.02 * v
            cons_n += 1

        w_c = lam / len(flips)
        if diag and cons_f is not None:
            g_a = _flat_grad(model)
            _bw(w_c * cons_f, retain=sup_f is not None)
            d = _flat_grad(model) - g_a
            g_cons = d if g_cons is None else g_cons + d
            del g_a, d
            if sup_f is not None:
                _bw(sup_w * sup_f)
        else:
            total = 0.0
            if cons_f is not None:
                total = total + w_c * cons_f
            if sup_f is not None:
                total = total + sup_w * sup_f
            if torch.is_tensor(total):
                _bw(total)                     # frees this view's graph NOW
        if sup_f is not None:
            sup_sum += float(sup_f.detach())

    if cons_n:
        cons_record.update(torch.tensor(cons_sum / cons_n), opt.batchsize)
    if cons_n and opt.fct_weit == 8:
        # Shares of pixels where a flipped view beats the upright (lead: the pixels --fct_lm_a
        # acts on) and where it beats a wrong upright (wl: where a < 2 pulls toward the error).
        for key, v in (('lead_frac', float(lead_sum) / cons_n), ('wl_frac', float(wl_sum) / cons_n)):
            state[key] = v if state.get(key) is None else 0.98 * state[key] + 0.02 * v
    if g_cons is not None:
        g_sup = _flat_grad(model) - g_cons
        ratio = g_cons.norm() / (g_sup.norm() + 1e-12)
        cos = F.cosine_similarity(g_cons, g_sup, dim=0)
        state['diag'] = (float(ratio), float(cos))
        del g_sup, g_cons
    n_sup = n_views if opt.fct_sup else 1
    return torch.tensor(sup_sum / n_sup)


def _flip_each(t, o):
    """Orient each sample of an (N, C, H, W) batch: o = 0 upright, 1 left-right, 2 upside-down."""
    h = (o == 1).view(-1, 1, 1, 1)
    v = (o == 2).view(-1, 1, 1, 1)
    return torch.where(h, t.flip(-1), torch.where(v, t.flip(-2), t))


def _orient8_each(t, o):
    """Orient each sample of a square (N, C, H, W) batch by one of the 8 exact symmetries of the
    square: o = 4 f + k means a left-right flip if f = 1, then k quarter turns (torch.rot90 over
    H, W). o = 0 upright, 2 a half turn, 4 left-right, 6 upside-down (left-right, then a half
    turn); 1, 3, 5, 7 are the quarter turns, with and without the flip. No interpolation."""
    out = t.clone()
    for code in range(8):
        idx = (o == code).nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            continue
        x = t[idx]
        if code >= 4:
            x = x.flip(-1)
        if code % 4:
            x = torch.rot90(x, code % 4, dims=(-2, -1))
        out[idx] = x
    return out


def _flip_control_step(model, images, gts, extra, opt, state, _bw):
    """The flips-only control of the three supervised views (--flip_control 1).

    The loader serves 3 x --batchsize images. They run as three passes of --batchsize
    DIFFERENT images, each image turned at random (uniformly) to upright, left-right or
    upside-down -- the views' three orientations -- with its mask, and each pass is
    supervised with the host's loss at weight (pass size) / (3 x --batchsize), 1/3 for a full
    batch. The optimizer then steps once, as after the views' three passes. So per optimizer
    step the control and the views run the same number of passes of the same size; they
    differ only in that the views show ONE batch in all three orientations, while the control
    shows three batches, each in a random orientation. Orientations come from their own
    generator (state['flip_gen']), so the global RNG -- data order, depth masks -- is untouched.
    Returns the mean supervised loss over the passes, for the log.

    With --flip_passes 1 the loader serves one ordinary batch, run as one pass: standard flip
    augmentation at the stock cost per step. With --orientations 8 each image takes one of the
    eight exact symmetries of the square (_orient8_each) instead of the views' three.
    """
    b = opt.batchsize
    passes = getattr(opt, 'flip_passes', 3)
    n_or = getattr(opt, 'orientations', 3)
    orient = _flip_each if n_or == 3 else _orient8_each
    gen = state['flip_gen']
    total = 0.0
    for s in range(0, images.shape[0], b):
        x, y = images[s:s + b], gts[s:s + b]
        o = torch.randint(0, n_or, (x.shape[0],), generator=gen).to(x.device)
        x, y = orient(x, o), orient(y, o)
        ex = [orient(e[s:s + b], o) for e in extra]
        with autocast(enabled=bool(opt.amp)):
            loss = HOST.sup_loss(HOST.heads(model(x)), y, *ex)
        w = x.shape[0] / (float(passes) * b)
        _bw(w * loss)                          # frees this pass's graph NOW
        total += float(loss.detach()) * w
        state['flip_counts'] = state.get('flip_counts', [0] * n_or)
        for k in range(n_or):
            state['flip_counts'][k] += int((o == k).sum())
    return torch.tensor(total)


# ELOC screening arms use fixed, matched candidate sets. IDs follow D4: 4+k = R^k H.
ELOC_ARMS = {'A3': ((0, 4, 7), 'mean'), 'A4': ((0, 4, 6), 'max'),
             'A5': ((0, 4, 7), 'max'), 'A6': ((0, 4, 6), 'mean')}


def _eloc_transform(t, code):
    if code >= 4:
        t = torch.flip(t, dims=(-1,))
    return torch.rot90(t, code % 4, dims=(-2, -1)) if code % 4 else t


def _eloc_vector(model, images, gts, code):
    x, y = _eloc_transform(images, code), _eloc_transform(gts, code)
    heads = HOST.heads(model(x))
    if len(heads) != 8:
        raise RuntimeError('PraNet-V2 ELOC requires four foreground and four background heads')
    return sum(structure_loss_fgbg_per_image(heads[k], heads[k+4], y, 1-y)
               for k in (3, 2, 1, 0))


def _eloc_step(model, images, gts, opt, state, backward):
    """Full-batch per-view scoring; replay train-mode RNG/buffers for exact selected loss.

    Replaying whole candidate batches preserves BatchNorm context. Each candidate
    advances running statistics once, as in the sequential mean arm. Backward
    is streamed so only one candidate graph is resident at a time.
    """
    codes, aggregation = ELOC_ARMS[opt.eloc_arm]
    n = images.shape[0]
    if getattr(opt, 'erf_mode', None) and state.get('erf_active'):
        return _erf_step(model, images, gts, opt, state, backward)
    if aggregation == 'mean':
        total = 0.0
        for code in codes:
            with autocast(enabled=bool(opt.amp)):
                v = _eloc_vector(model, images, gts, code)
                loss = v.mean() / len(codes)
            backward(loss)
            total += float(loss.detach())
        return images.new_tensor(total)

    rng0 = _rng_snapshot()
    buffers = [(b, b.detach().clone()) for b in model.buffers()]
    with torch.no_grad():
        with autocast(enabled=bool(opt.amp)):
            scored = torch.stack([_eloc_vector(model, images, gts, c) for c in codes], dim=1)
        for buf, saved in buffers:
            buf.copy_(saved)
    _rng_restore(rng0)
    chosen = scored.argmax(dim=1)
    total = 0.0
    for j, code in enumerate(codes):
        with autocast(enabled=bool(opt.amp)):
            v = _eloc_vector(model, images, gts, code)
            loss = (v * (chosen == j)).sum() / n
        backward(loss)
        total += float(loss.detach())
    if not torch.isfinite(scored).all() or not np.isfinite(total):
        raise RuntimeError('ELOC nonfinite score or replay loss')
    if not np.isclose(total, float(scored.max(dim=1).values.mean()), rtol=1e-3, atol=1e-4):
        raise RuntimeError('ELOC replay loss differs from scored maximum')
    counts = torch.bincount(chosen, minlength=len(codes)).detach().cpu().tolist()
    state['eloc_counts'] = [a+b for a,b in zip(state.get('eloc_counts', [0]*len(codes)), counts)]
    if not state.get('eloc_replay_logged'):
        print('ELOC first step: candidates={} selected_counts={} scored_max={:.6f} replay_loss={:.6f}'
              .format(codes, counts, float(scored.max(dim=1).values.mean()), total), flush=True)
        state['eloc_replay_logged'] = True
    return images.new_tensor(total)


def _erf_step(model, images, gts, opt, state, backward):
    from lib.erf_training import choose_masks, recovery_loss, margins, WEIGHT
    codes = (0, 4, 6)
    rng0 = _rng_snapshot()
    buffers = [(b, b.detach().clone()) for b in model.buffers()]
    with torch.no_grad():
        with autocast(enabled=bool(opt.amp)):
            logits = []
            for c in codes:
                h = HOST.heads(model(_eloc_transform(images, c)))
                logits.append(_eloc_transform(HOST.logit(h).float(), c))
        for buf, saved in buffers:
            buf.copy_(saved)
        masks = choose_masks(logits, gts, opt.erf_mode)
        if not state.get('erf_logged'):
            shared = torch.stack([margins(z, gts) > 0 for z in logits]).all(0)
            selected = [a | b for a,b in masks]
            fraction = sum(int((m & shared).sum()) for m in selected) / max(1, sum(int(m.sum()) for m in selected))
            print('ERF active: mode={} weight={} shared_selected_fraction={:.6f}'.format(opt.erf_mode, WEIGHT, fraction), flush=True)
            state['erf_logged'] = True
    _rng_restore(rng0)
    total = 0.
    for i,c in enumerate(codes):
        with autocast(enabled=bool(opt.amp)):
            y = _eloc_transform(gts, c)
            h = HOST.heads(model(_eloc_transform(images, c)))
            sup = sum(structure_loss_fgbg_per_image(h[k], h[k+4], y, 1-y)
                      for k in (3,2,1,0)).mean()
            z = HOST.logit(h)
            aligned = _eloc_transform(z.float(), c)
            if opt.smoke_steps:
                torch.testing.assert_close(aligned.detach(), logits[i], rtol=1e-3, atol=1e-3)
            aux = recovery_loss(aligned, gts, masks[i])
            loss = (sup + WEIGHT * aux) / len(codes)
        backward(loss)
        total += float(loss.detach())
    if not np.isfinite(total):
        raise RuntimeError('Nonfinite ERF loss')
    return images.new_tensor(total)


def train(train_loader, model, optimizer, epoch, opt, state):
    from lib.erf_training import WARMUP_EPOCHS
    state['erf_active'] = bool(opt.erf_mode and (epoch > WARMUP_EPOCHS or opt.smoke_steps))
    model.train()
    v2 = _fct_v2(opt)
    scaler = state.get('scaler')
    size_rates = opt.size_rates or ([0.75, 1, 1.25] if opt.multiscale else [1])
    loss_record = AvgMeter()
    cons_record = AvgMeter()

    for i, pack in enumerate(train_loader, start=1):
        if opt.smoke_steps and i > opt.smoke_steps:
            break
        HOST.progress = i / state['total_step']    # this batch's place in the epoch (ASGNet's loss uses it)
        for rate in size_rates:
            optimizer.zero_grad()
            images, gts, *extra = pack             # extra: targets a host's own loader adds (ASGNet's edges)
            images = Variable(images).cuda()
            gts = Variable(gts).cuda()
            extra = [Variable(e).cuda() for e in extra]

            trainsize = int(round(opt.trainsize * rate / 32) * 32)
            if rate != 1:
                images = F.upsample(images, size=(trainsize, trainsize),
                                    mode='bilinear', align_corners=True)
                gts = F.upsample(gts, size=(trainsize, trainsize),
                                 mode='bilinear', align_corners=True)
                extra = [F.upsample(e, size=(trainsize, trainsize), mode='bilinear',
                                    align_corners=True) for e in extra]

            do_fct = bool(opt.fct) and (rate == 1 or v2 and opt.fct_all_scales)
            lam = 0.0
            if do_fct:
                it = state['iter']
                lam = opt.fct_weight
                if opt.fct_warmup_iters > 0 and it < opt.fct_warmup_iters:
                    lam = opt.fct_weight * (it / float(opt.fct_warmup_iters))
                # Warmup counts BATCHES: advance once per batch, at rate 1.
                if rate == 1:
                    state['iter'] += 1

            # --accum k: the batch runs as k parts, each backwarded with weight (part
            # size / batch size), and the optimizer steps once, so the batch-mean losses
            # add up to the whole batch's in a fraction of the memory.
            n_batch, loss_sum = images.shape[0], 0.0
            for images, gts, extra in _parts(opt.accum, opt.batchsize, images, gts, extra):
                w_part = images.shape[0] / n_batch
                # Snapshot the RNG so every view of this sample can be given the
                # SAME stochastic-depth mask. Without this, f(x) and f(flip x) draw
                # independent DropPath masks and the consistency term measures that
                # noise instead of flip non-equivariance.
                rng0 = _rng_snapshot() if (do_fct and opt.fct_sync_rng) else None
                # --fct_up's flipped passes without gradients run first, while no graph
                # is alive, so they add nothing to the peak memory.
                flip_probs = (_flip_probs(model, images, opt, rng0)
                              if do_fct and v2 and (opt.fct_up or opt.fct_pair_weight > 0) and lam > 0 else None)

                def _bw(t, retain=False):
                    """Backward one term, accumulating into .grad."""
                    if w_part != 1.0:
                        t = t * w_part
                    if scaler is not None:
                        scaler.scale(t).backward(retain_graph=retain)
                    else:
                        t.backward(retain_graph=retain)

                if opt.eloc_arm:
                    if extra:
                        raise RuntimeError('ELOC screening expects PraNet-V2 image/mask pairs')
                    loss = _eloc_step(model, images, gts, opt, state, _bw)
                    if opt.accum > 1:
                        loss_sum += float(loss.detach()) * w_part
                    continue

                if opt.flip_control:
                    loss = _flip_control_step(model, images, gts, extra, opt, state, _bw)
                    continue

                # ---- supervised view --------------------------------------
                with autocast(enabled=bool(opt.amp)):
                    heads = HOST.heads(model(images))
                    loss = HOST.sup_loss(heads, gts, *extra)
                    # Target for the consistency term, taken from this same
                    # forward. In seq mode it is detached so this graph can be
                    # freed immediately.
                    p_o = torch.sigmoid(HOST.logit(heads)) if do_fct else None

                if do_fct and v2:
                    loss = _fct_v2_step(model, images, gts, heads, loss, lam, rng0,
                                        opt, state, cons_record, _bw, rate == 1, extra,
                                        flip_probs)
                elif do_fct and opt.fct_mode == 'seq':
                    p_o = p_o.detach()
                    _bw(loss)                      # frees the supervised graph NOW
                    n = images.shape[0] if opt.fct_sub <= 0 else min(opt.fct_sub, images.shape[0])
                    w = 0.5 * lam if opt.fct_vflip else lam
                    cons_total = 0.0
                    for flip in (['h', 'v'] if opt.fct_vflip else ['h']):
                        f = _hflip if flip == 'h' else _vflip
                        if rng0 is not None:
                            _rng_restore(rng0)   # same depth mask as the main view
                        with autocast(enabled=bool(opt.amp)):
                            pf = f(_prob(model, f(images[:n])))
                            c = F.mse_loss(pf, p_o[:n])
                        _bw(w * c)                 # frees this view's graph NOW
                        cons_total += float(c.detach())
                    cons_record.update(torch.tensor(cons_total / (2 if opt.fct_vflip else 1)),
                                       opt.batchsize)
                else:
                    if do_fct:
                        n = images.shape[0] if opt.fct_sub <= 0 else min(opt.fct_sub, images.shape[0])
                        if rng0 is not None:
                            _rng_restore(rng0)
                        with autocast(enabled=bool(opt.amp)):
                            cons = flip_consistency(model, images[:n], p_o[:n],
                                                    use_vflip=bool(opt.fct_vflip),
                                                    rng0=rng0)
                            loss = loss + lam * cons
                        cons_record.update(cons.data, opt.batchsize)
                    _bw(loss)
                if opt.accum > 1:
                    loss_sum += float(loss.detach()) * w_part

            if scaler is not None:
                scaler.unscale_(optimizer)      # clip on real, unscaled grads
                if opt.smoke_steps and not all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None):
                    raise RuntimeError('Nonfinite smoke-test gradient')
                if opt.clip > 0:
                    clip_gradient(optimizer, opt.clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                if opt.smoke_steps and not all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None):
                    raise RuntimeError('Nonfinite smoke-test gradient')
                if opt.clip > 0:
                    clip_gradient(optimizer, opt.clip)
                optimizer.step()
            if state.get('ema') is not None:
                _ema_update(state['ema'], model, opt.ema, state['ema_step'])
                state['ema_step'] += 1

            if rate == 1:
                loss_record.update(loss.data if opt.accum <= 1 else torch.tensor(loss_sum), opt.batchsize)

        if i % 20 == 0 or i == state['total_step']:
            msg = ('{} Epoch [{:03d}/{:03d}], Step [{:04d}/{:04d}], loss: {:0.4f}'
                   .format(datetime.now(), epoch, opt.epoch, i, state['total_step'],
                           loss_record.show()))
            if opt.fct:
                if opt.fct_weight > 0:
                    lbl = 'cons_kl' if (v2 and opt.fct_loss == 'bce') else 'cons'
                    msg += ', {}: {:0.5f}'.format(lbl, cons_record.show())
                if state.get('diag') is not None:
                    msg += ', |g_cons|/|g_sup|: {:0.3f}, cos: {:+0.3f}'.format(*state['diag'])
                if state.get('up_frac') is not None:
                    msg += ', up: {:0.4f}'.format(state['up_frac'])
                if state.get('lead_frac') is not None:
                    msg += ', lead: {:0.4f}, wl: {:0.4f}'.format(state['lead_frac'], state['wl_frac'])
                if state.get('pair') is not None:
                    msg += ', pair: {:0.5f}'.format(state['pair'])
            print(msg)

    os.makedirs(opt.train_save, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(opt.train_save, 'last.pth'))
    if opt.save_every_epoch:
        torch.save(model.state_dict(),
                   os.path.join(opt.train_save, '{}PolypPVT.pth'.format(epoch)))

    ema = state.get('ema')
    if ema is not None:
        torch.save(ema.state_dict(), os.path.join(opt.train_save, 'last_ema.pth'))

    if opt.eval_every > 1 and epoch % opt.eval_every != 0:
        return
    scores, meandice = evaluate_all(model, opt.test_path, opt.val_path)
    for name, d in scores.items():
        logging.info('epoch: {}, dataset: {}, dice: {}'.format(epoch, name, d))
        print(name, ': ', d)
    print('validation dice: ' if opt.val_path else 'mean: ', meandice)

    if meandice > state['best']:
        state['best'] = meandice
        torch.save(model.state_dict(), os.path.join(opt.train_save, 'PolypPVT.pth'))
        print('#' * 30, 'best', meandice, 'epoch', epoch)
        logging.info('#' * 30 + 'best:{}'.format(meandice))
    _save_indomain(model, scores, epoch, opt, state, 'best_in', 'PolypPVT_indomain.pth', '')

    if ema is not None:
        scores, meandice = evaluate_all(ema, opt.test_path, opt.val_path)
        for name, d in scores.items():
            logging.info('EMA epoch: {}, dataset: {}, dice: {}'.format(epoch, name, d))
            print('EMA', name, ': ', d)
        print('EMA mean: ', meandice)
        if meandice > state['best_ema']:
            state['best_ema'] = meandice
            torch.save(ema.state_dict(), os.path.join(opt.train_save, 'PolypPVT_ema.pth'))
            print('#' * 30, 'EMA best', meandice)
            logging.info('#' * 30 + 'EMA best:{}'.format(meandice))
        _save_indomain(ema, scores, epoch, opt, state, 'best_in_ema', 'PolypPVT_ema_indomain.pth', 'EMA ')


def _save_indomain(model, scores, epoch, opt, state, key, fname, tag):
    """--save_indomain 1: keep the epoch with the best mean of Kvasir and CVC-ClinicDB, the two
    test sets whose images come from the training datasets. The other three test sets and
    PolypGen play no part in this pick (the in-domain rule, research/reports/INDOMAIN_PICK_1288.md)."""
    if not opt.save_indomain:
        return
    s = (scores['Kvasir'] + scores['CVC-ClinicDB']) / 2.0
    if s > state[key]:
        state[key] = s
        torch.save(model.state_dict(), os.path.join(opt.train_save, fname))
        print('#' * 30, '{}in-domain best'.format(tag), s, 'epoch', epoch)
        logging.info('#' * 30 + '{}in-domain best:{} epoch {}'.format(tag, s, epoch))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epoch', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--optimizer', type=str, default='AdamW',
                        help='AdamW (weight decay --weight_decay, 1e-4 in the stock recipe), Adam '
                             '(no weight decay, as in PraNet-V2) or anything else for SGD')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help='weight decay of AdamW and SGD: 1e-4, the stock recipe; SAM2-UNet '
                             'uses 5e-4. Adam has none')
    parser.add_argument('--host', type=str, default='polyppvt', choices=sorted(HOSTS),
                        help='the model to train: polyppvt (this repo), pranetv2 (PraNet-V2, '
                             'Res2Net-50), asgnet (ASGNet, PVTv2-b3) or sam2unet (SAM2-UNet, '
                             'Hiera-L), each with its paper\'s loss. See hosts.py')
    parser.add_argument('--host_root', type=str, default=None,
                        help='your clone of the host\'s code (default ../PraNet-V2/binary_seg, '
                             '../ASGNet/ASGNet_26_TCSVT or ../SAM2-UNet; setup_hosts.sh makes them)')
    parser.add_argument('--batchsize', type=int, default=16)
    parser.add_argument('--trainsize', type=int, default=352)
    parser.add_argument('--clip', type=float, default=0.5,
                        help='clamp every gradient element to [-clip, clip] (stock 0.5); 0 = no '
                             'clipping, as in SAM2-UNet\'s train.py')
    parser.add_argument('--decay_rate', type=float, default=0.1)
    parser.add_argument('--decay_epoch', type=int, default=50)
    parser.add_argument('--train_path', type=str, default='./dataset/TrainDataset/')
    parser.add_argument('--test_path', type=str, default='./dataset/TestDataset/')
    parser.add_argument('--val_path', type=str, default='',
                        help='folder (images/ + masks/) to select the best checkpoint on, '
                             'e.g. ./dataset/ValidationDataset; default empty = the mean of '
                             'the five test sets, the rule of every reported run')
    parser.add_argument('--train_save', type=str, default='./model_pth/PolypPVT_noaug/')

    # Scale augmentation: orthogonal to the flip group, so it does not clash
    # with FCT. On by default because it is part of the stock recipe.
    parser.add_argument('--multiscale', type=int, default=1,
                        help='1 = stock [0.75,1,1.25] multi-scale, 0 = single scale')
    parser.add_argument('--size_rates', type=float, nargs='+', default=None,
                        help='other multi-scale rates, in place of --multiscale; must include 1 '
                             '(SAM2-UNet\'s polyp recipe: 1 1.25). Each rate is its own step, '
                             'resized to round(trainsize * rate / 32) * 32 as in the stock loop')

    # Orientation augmentation. Off by default -- this script exists to remove
    # it. The flag is here for ONE purpose: testing whether the ~0.018 gap
    # between the no-aug arms and the released Polyp-PVT checkpoint is the
    # value of orientation augmentation. The released model may well have been
    # trained with it, since the stock --augmentation flag works from the
    # command line even though its default silently does not.
    #
    # Turning this ON re-enables RandomRotation(90) + V/H flips, which is
    # exactly the symmetry group FCT constrains. Do not combine it with --fct
    # and then report the result as an FCT measurement.
    parser.add_argument('--orientation_aug', type=int, default=0,
                        help='1 = re-enable RandomRotation + V/H flips (diagnostic only)')

    # Flip-consistency training. Consistency-only: flipped views are never
    # supervised by the GT, so this adds no augmentation of its own.
    parser.add_argument('--fct', type=int, default=0, help='1 = enable flip consistency')
    parser.add_argument('--fct_weight', type=float, default=0.5,
                        help='consistency weight; 0.05 is far too weak to install an '
                             'invariance when no augmentation supplies one')
    parser.add_argument('--fct_warmup_iters', type=int, default=300)
    parser.add_argument('--fct_vflip', type=int, default=1,
                        help='0 = horizontal flip only; halves the FCT memory cost')
    parser.add_argument('--fct_mode', type=str, default='seq', choices=['seq', 'joint'],
                        help="seq: backward each view separately against a DETACHED "
                             "target, so only one autograd graph is ever alive -- peak "
                             "memory is essentially the no-FCT baseline. joint: one "
                             "backward over all views, gradients flow through both "
                             "sides of the MSE; ~3x the activation memory")
    # --- FCT v2 (seq mode only). All defaults = the v1 behaviour above. ---
    parser.add_argument('--fct_sup', type=int, default=0,
                        help='1 = ALSO supervise the flipped views with structure_loss '
                             'against the GT; every view weighted 1/n_views. This is '
                             'deterministic flip augmentation, so run a --fct_weight 0 '
                             'control alongside it')
    parser.add_argument('--fct_loss', type=str, default='mse', choices=['mse', 'bce'],
                        help='mse = sigmoid-space MSE (v1). bce = soft BCE on logits '
                             'against the detached upright probability; no saturation '
                             'on confident pixels')
    parser.add_argument('--fct_weit', type=int, default=0, choices=[0, 1, 2, 3, 4, 5, 6, 7, 8],
                        help='per-pixel consistency weight. 0 = uniform. 1 = structure_loss '
                             'boundary weight 1 + 5|avgpool31(y) - y| (range 1..6). '
                             '2 = soft error weight 1 - |p_o - y|, divided by sum(w). '
                             '3 = error gate: 1 where the upright mask (p_o > 0.5) is right, 0 '
                             'where it is wrong, divided by all H*W pixels. 4 = boundary weight '
                             'times the error gate, divided by sum(boundary weight). 5 = relative '
                             'gate: 1 where the upright is closer to y than the flipped view, '
                             'divided by H*W. 6 = like 3, but the wrong pixels keep a weight '
                             'of 1 + p_o where y = 1 (missed polyp) and 1 - p_o where y = 0 '
                             '(false positive), divided by H*W. 7 = the weights of 6, but on the '
                             'wrong pixels the target is the label y instead of the wrong upright '
                             'prediction. 8 = lag-or-margin, per flipped view: 1 where the view '
                             'is at least as far from y as the upright, else max(0, 1 - a|p_o - y|) '
                             'with a = --fct_lm_a (default 2: 0 wherever the upright is wrong), '
                             'divided by H*W. All use the GT: pair with --fct_sup 1')
    parser.add_argument('--fct_up', type=int, default=0, choices=[0, 1],
                        help='1 = the upright view also learns from the flips: where the '
                             'flipped view closest to y is closer than the upright view, the '
                             'upright logits are pulled toward that flip\'s detached probability '
                             '(always toward y), weighted like one flip\'s term (lam / n_flips). '
                             'Costs one forward pass without gradients per flip. FCT v2 only')
    parser.add_argument('--fct_flip_pull', type=int, default=1, choices=[0, 1],
                        help='0 = the flipped views are not pulled to the upright view: with '
                             '--fct_up 1 only the pull of the upright view to the best flipped view '
                             'remains (an ablation of FCT\'s components). The flipped views stay '
                             'supervised per --fct_sup. Default 1')
    parser.add_argument('--fct_lm_a', type=float, default=2.0,
                        help='lag-or-margin factor a (--fct_weit 8): where a flipped view beats '
                             'the upright, w = max(0, 1 - a|p_o - y|). 2 (default) is the only '
                             'value that gives every wrong upright w = 0 and every right one '
                             'w > 0; below 2 some pull toward a wrong upright remains, above 2 a '
                             'right upright can lose its pull. Other values are for the sweep')
    parser.add_argument('--fct_focal', type=float, default=0.0,
                        help='focal consistency: scale each pixel\'s pull of a flipped view toward '
                             'the upright by |p_f - p_o|^gamma (detached), divided by its per-image '
                             'mean, so the pull moves to the pixels where the views disagree without '
                             'changing its total. 0 = off (FCT); 2 = the focal-loss value')
    parser.add_argument('--fct_pair_weight', type=float, default=0.0,
                        help='pull between the flipped views: each flipped view is also pulled '
                             'toward the other flipped view\'s detached probability, weighted like '
                             'its pull toward the upright (--fct_weit 8 or 0) and by '
                             'fct_pair_weight / n_flips. 0 = off (FCT); needs --fct_vflip 1')
    parser.add_argument('--seed', type=int, default=-1,
                        help='seed python/numpy/torch RNGs (-1 = unseeded, as before). '
                             'cuDNN kernels can still make runs differ slightly')
    parser.add_argument('--fct_all_scales', type=int, default=0,
                        help='1 = run the flipped views at every multi-scale rate, not '
                             'only rate 1 (~3x the FCT cost)')
    parser.add_argument('--grad_diag', type=int, default=0,
                        help='every N batches, log |g_cons|/|g_sup| and their cosine '
                             '(needs --fct_weight > 0); 0 = off')
    parser.add_argument('--fct_sub', type=int, default=0,
                        help='compute the consistency term on only the first N samples '
                             'of each batch (0 = whole batch). Cuts FCT memory without '
                             'touching the supervised loss or the effective batch size')

    # --- memory ---
    # Escalate in this order when you hit OOM:
    #   1. --amp 1          (roughly halves activation memory, both arms)
    #   2. --fct_sub 8      (consistency on half the batch)
    #   3. --fct_vflip 0    (one flip instead of two)
    #   4. --batchsize 8    (last resort: changes the recipe)
    # Use the SAME settings for the no-FCT arm, or the arms are not comparable.
    parser.add_argument('--amp', type=int, default=0,
                        help='1 = mixed precision. Apply to BOTH arms or they differ '
                             'by more than the thing being measured')

    # --- stochastic depth ---
    # pvt_v2_b2 is constructed with drop_path_rate=0.1, so in train() mode every
    # forward samples an INDEPENDENT stochastic-depth mask across its 16 blocks.
    # The consistency term compares f(x) against unflip(f(flip x)); with
    # DropPath live those two differ by the flip non-equivariance we want to
    # measure AND by two independent depth masks, which is pure noise. Set this
    # to 0 for any FCT run, and use the same value on the no-FCT arm.
    parser.add_argument('--drop_path', type=float, default=0.1,
                        help='stochastic depth rate; 0.1 = stock. Safe to leave at '
                             'stock when --fct_sync_rng 1')
    parser.add_argument('--fct_sync_rng', type=int, default=1,
                        help='restore the RNG before each flipped forward so every view '
                             'of a sample gets the SAME DropPath mask. This is what makes '
                             'the consistency term measure flip non-equivariance rather '
                             'than depth-mask noise, and it lets stochastic depth stay at '
                             'its stock 0.1 instead of being switched off')

    # --- housekeeping ---
    parser.add_argument('--ema', type=float, default=0.0,
                        help='weight EMA decay, e.g. 0.999 (0 = off). Saves last_ema.pth '
                             'every epoch and PolypPVT_ema.pth on the EMA best')
    parser.add_argument('--save_every_epoch', type=int, default=0,
                        help='1 = keep a checkpoint per epoch (~100MB x epochs). '
                             'Default keeps only best + last')
    parser.add_argument('--lr_decay_epoch', type=int, default=None,
                        help='the stock loop calls adjust_lr(..., 0.1, 200), which from epoch 200 on '
                             'multiplies the rate by 0.1 EVERY epoch (it compounds), so the rate '
                             'is ~0 a few epochs later. Harmless for the 99-epoch runs, which never '
                             'get there; a longer run must choose: 0 = constant rate, as every '
                             '99-epoch run had; N = the stock call with N in place of 200. '
                             'Default: the stock 200, refused for runs that reach it')
    parser.add_argument('--eval_every', type=int, default=1,
                        help='evaluate the 5 test sets every N epochs')
    parser.add_argument('--flip_control', type=int, default=0,
                        help='1 = the flips-only control of the three supervised views: the loader '
                             'serves 3 x --batchsize images, run as three passes of --batchsize '
                             'different images, each turned at random to upright, left-right or '
                             'upside-down, each pass weighted 1/3, one optimizer step. Same passes '
                             'and steps per optimizer step as the views; give it 3x their epochs '
                             '(and --eval_every 3) to match their steps and evaluations. Needs '
                             '--fct 0 and --orientation_aug 0')
    parser.add_argument('--flip_passes', type=int, default=3,
                        help='--flip_control: passes of --batchsize different images per optimizer '
                             'step; the loader serves this many x --batchsize. 3 = the views\' '
                             'compute per step; 1 = standard augmentation, one ordinary batch per step')
    parser.add_argument('--orientations', type=int, default=3, choices=[3, 8],
                        help='--flip_control: 3 = upright, left-right, upside-down (the views\' '
                             'three); 8 = the eight exact symmetries of the square (flips and '
                             'quarter turns, no interpolation)')
    parser.add_argument('--save_indomain', type=int, default=0,
                        help='1 = also keep the epoch best on Kvasir + CVC-ClinicDB '
                             '(PolypPVT_indomain.pth; PolypPVT_ema_indomain.pth with --ema)')
    parser.add_argument('--accum', type=int, default=1,
                        help='run each batch as this many parts and step once (gradient '
                             'accumulation), so a paper\'s batch size fits on one GPU; the '
                             'effective batch stays --batchsize. A short last batch runs as '
                             'fewer parts, none bigger than a full batch\'s')

    parser.add_argument('--binary_attention', choices=['legacy','global','spatial'], default='legacy',
                        help='pinned PraNet-V2 binary attention experiment')
    parser.add_argument('--erf_mode', choices=['hard', 'persistent'], default=None,
                        help='training-time error recovery screening; requires A6')
    parser.add_argument('--eloc_arm', choices=sorted(ELOC_ARMS), default=None,
                        help='A3 mean D4, A4 max flips, A5 max D4, A6 mean flips; PraNet-V2 only')
    parser.add_argument('--smoke_steps', type=int, default=0,
                        help='limit batches per epoch for isolated smoke runs; never use for screening')
    opt = parser.parse_args()
    if opt.smoke_steps < 0 or (opt.smoke_steps and opt.epoch != 2):
        parser.error('--smoke_steps requires nonnegative count and --epoch 2')
    if opt.val_path:
        if not os.path.isdir(os.path.join(opt.val_path, 'images')) or not any(
                os.path.isdir(os.path.join(opt.val_path, d)) for d in ('masks', 'gt')):
            parser.error('--val_path requires an existing images/ and masks/ or gt/ directory')
        if opt.save_indomain:
            parser.error('--save_indomain conflicts with validation-only checkpoint selection')
    if opt.binary_attention != 'legacy' and (opt.host != 'pranetv2' or opt.eloc_arm != 'A6' or opt.erf_mode):
        parser.error('binary attention screen requires PraNet-V2 A6 with ERF mining disabled')
    if opt.erf_mode and opt.eloc_arm != 'A6':
        parser.error('--erf_mode requires --eloc_arm A6')
    if opt.eloc_arm and (opt.host != 'pranetv2' or opt.fct or opt.flip_control
                         or opt.orientation_aug or not opt.val_path or opt.ema > 0):
        parser.error('--eloc_arm requires PraNet-V2, --val_path, and FCT/flip control/orientation augmentation/EMA off')
    if _fct_v2(opt) and opt.fct_mode != 'seq':
        parser.error('--fct_sup/--fct_loss bce/--fct_weit/--fct_all_scales/--grad_diag '
                     'are implemented for --fct_mode seq only')
    if opt.fct_up and not _fct_v2(opt):
        parser.error('--fct_up needs the FCT v2 path (for example --fct 1 --fct_sup 1)')
    if not opt.fct_flip_pull and not opt.fct_up:
        parser.error('--fct_flip_pull 0 needs --fct_up 1 (for no pulls at all, use --fct_weight 0)')
    if opt.fct_lm_a != 2.0 and opt.fct_weit != 8:
        parser.error('--fct_lm_a only applies to the lag-or-margin weight (--fct_weit 8)')
    if opt.fct_lm_a < 0:
        parser.error('--fct_lm_a must be >= 0')
    if opt.fct_focal < 0 or opt.fct_pair_weight < 0:
        parser.error('--fct_focal and --fct_pair_weight must be >= 0')
    if opt.fct_pair_weight > 0 and (not opt.fct_vflip or not opt.fct_flip_pull or opt.fct_weit not in (0, 8)):
        parser.error('--fct_pair_weight needs --fct_vflip 1, --fct_flip_pull 1 and --fct_weit 8 or 0')
    if opt.size_rates is not None and 1.0 not in opt.size_rates:
        parser.error('--size_rates must include 1: the loss is logged and the FCT warmup counted there')
    if opt.fct_weit and not opt.fct_sup:
        print('!! --fct_weit without --fct_sup 1: the weight is built from the GT, so '
              'labels reach the otherwise unsupervised flipped views.')
    if opt.flip_control and (opt.fct or opt.orientation_aug or opt.accum > 1):
        parser.error('--flip_control 1 needs --fct 0, --orientation_aug 0 and --accum 1')
    if opt.flip_passes < 1:
        parser.error('--flip_passes must be >= 1')
    if (opt.flip_passes != 3 or opt.orientations != 3) and not opt.flip_control:
        parser.error('--flip_passes and --orientations apply to --flip_control 1 only')

    os.makedirs(opt.train_save, exist_ok=True)
    logging.basicConfig(filename=os.path.join(opt.train_save, 'train_log_noaug.log'),
                        format='[%(asctime)s-%(filename)s-%(levelname)s:%(message)s]',
                        level=logging.INFO, filemode='a', datefmt='%Y-%m-%d %I:%M:%S %p')

    # Preflight: fail now with a clear message rather than after the data loads.
    HOST = get_host(opt.host, opt.host_root)
    HOST.preflight(opt)
    for _d in ('{}/images/'.format(opt.train_path), '{}/masks/'.format(opt.train_path)):
        if not os.path.isdir(_d):
            raise FileNotFoundError('Missing training directory: {}'.format(_d))
    if not opt.val_path:
        for _s in TESTSETS:
            _d = os.path.join(opt.test_path, _s, 'masks')
            if not os.path.isdir(_d):
                raise FileNotFoundError('Missing test directory: {}'.format(_d))

    if opt.seed >= 0:
        import random
        random.seed(opt.seed)
        np.random.seed(opt.seed)
        torch.manual_seed(opt.seed)
        torch.cuda.manual_seed_all(opt.seed)
    model = HOST.build().cuda()
    if opt.binary_attention != 'legacy':
        from lib.binary_attention import install, PIN
        from hosts import clone_commit
        if clone_commit(opt.host_root) != PIN:
            raise RuntimeError('Binary attention requires pinned upstream host')
        install(model,opt.binary_attention,verify=bool(opt.smoke_steps))
        with open(os.path.join(opt.train_save, 'attention_mode.txt'),'w') as f:
            f.write(opt.binary_attention+'\n')

    # Stochastic depth. Must be 0 for FCT to measure flip non-equivariance
    # rather than depth-mask noise; must match across arms either way.
    drop_path = HOST.set_drop_path(model, opt.drop_path)   # None: the model has none
    if opt.fct and drop_path and not opt.fct_sync_rng:
        print('!' * 78)
        print('WARNING: --fct 1, --drop_path {:.3f}, --fct_sync_rng 0.'.format(opt.drop_path))
        print('  Stochastic depth is active and the views are NOT sharing a depth')
        print('  mask, so the consistency term will be dominated by that noise')
        print('  rather than by flip non-equivariance.')
        print('  Use --fct_sync_rng 1 (preferred) or --drop_path 0 on BOTH arms.')
        print('!' * 78)

    params = model.parameters()
    if opt.optimizer == 'AdamW':
        optimizer = torch.optim.AdamW(params, opt.lr, weight_decay=opt.weight_decay)
    elif opt.optimizer == 'Adam':
        optimizer = torch.optim.Adam(params, opt.lr)
    else:
        optimizer = torch.optim.SGD(params, opt.lr, weight_decay=opt.weight_decay, momentum=0.9)
    print(optimizer)

    image_root = '{}/images/'.format(opt.train_path)
    gt_root = '{}/masks/'.format(opt.train_path)

    # A host may train with its paper's own loader and augmentation (ASGNet's edges,
    # flips, crops, rotation, colour and label noise); otherwise this repo's.
    train_loader = HOST.train_loader(opt)
    if train_loader is not None and opt.flip_control:
        raise SystemExit('--flip_control 1 needs this repo\'s loader; {} brings its own'.format(HOST.name))
    if train_loader is None:
        # The loader gates on `augmentations == 'True'` -- a STRING compare -- so
        # the string is what turns it on. Anything else (including the bool True)
        # lands in the no-augmentation branch: Resize -> ToTensor -> Normalize.
        _aug = 'True' if opt.orientation_aug else False
        # --flip_control: three passes of different images per optimizer step
        train_loader = get_loader(image_root, gt_root,
                                  batchsize=opt.batchsize * (opt.flip_passes if opt.flip_control else 1),
                                  trainsize=opt.trainsize, augmentation=_aug)

    print('#' * 20, 'Start Training (no orientation augmentation)', '#' * 20)
    print('MODEL')
    print('  ' + HOST.describe())
    print('AUGMENTATION IN EFFECT')
    if HOST.loader_note:
        print('  ' + HOST.loader_note)
    else:
        print('  orientation (flip/rotate) : {}'.format(
            'ON   (RandomRotation + V/H flips) -- DIAGNOSTIC ARM' if opt.orientation_aug else 'OFF'))
        if opt.orientation_aug and opt.fct:
            print('  !! --orientation_aug with --fct: the augmentation supplies the very')
            print('     symmetry the consistency term constrains. Not an FCT measurement.')
        print('  photometric               : OFF  (this repo has none)')
    if opt.size_rates:
        print('  multi-scale rates         : {}  (--size_rates)'.format(
            ' '.join('{:g}'.format(r) for r in opt.size_rates)))
    else:
        print('  multi-scale [0.75,1,1.25] : {}'.format('ON' if opt.multiscale else 'OFF'))
    if drop_path is None:
        print('  stochastic depth          : none in this model')
    else:
        print('  stochastic depth          : {:.3f}{}'.format(
            drop_path,
            '  (mask shared across views)' if (opt.fct and opt.fct_sync_rng) else ''))
    print('DATA')
    _n_img = len([f for f in os.listdir(image_root)
                  if f.lower().endswith(('.jpg', '.png'))])
    _n_use = len(train_loader.dataset)
    print('  train images on disk       : {}'.format(_n_img))
    print('  usable pairs after filter  : {}{}'.format(
        _n_use, '' if _n_use == _n_img else '   <-- filter_files dropped {}'.format(_n_img - _n_use)))
    if _n_img != 1450:
        print('  !! the standard Polyp-PVT / PraNet split is 1450 images')
        print('     (900 Kvasir + 550 CVC-ClinicDB). Results are NOT comparable')
        print('     to the released checkpoint, which was trained on the full set.')
    print('TRAINING')
    print('  batchsize {}{}  trainsize {}  amp {}  epochs {} (loop runs 1..{})'.format(
        opt.batchsize, ' as {} parts (--accum)'.format(opt.accum) if opt.accum > 1 else '',
        opt.trainsize, bool(opt.amp), opt.epoch, opt.epoch - 1))
    # adjust_lr is called with decay_epoch 200 (--lr_decay_epoch), so for any run
    # shorter than that decay = 0.1**0 = 1 and the multiply is a no-op: the
    # learning rate never changes. Past it the multiply compounds every epoch. --decay_rate and --decay_epoch are parsed
    # but never read. Both are stock behaviour, left alone so the recipe stays
    # faithful to the released one, but stated here so nobody assumes a
    # schedule that is not running. A host can bring its paper's schedule instead.
    lr_schedule = HOST.lr_schedule(optimizer, opt)
    lr_decay_epoch = 200 if opt.lr_decay_epoch is None else opt.lr_decay_epoch
    if lr_schedule is None and opt.lr_decay_epoch is None and opt.epoch - 1 >= lr_decay_epoch:
        raise SystemExit('--epoch {} runs past epoch 200, where the stock adjust_lr starts multiplying '
                         'the rate by 0.1 every epoch: training would stop there. Pass --lr_decay_epoch 0 '
                         'for a constant rate (as every 99-epoch run had), or --lr_decay_epoch N to keep '
                         'the stock call from epoch N.'.format(opt.epoch))
    if lr_schedule is not None:
        print('  lr {} {}'.format(opt.lr, HOST.lr_note))
    elif lr_decay_epoch > 0 and opt.epoch - 1 >= lr_decay_epoch:
        print('  lr {} constant to epoch {}, then x0.1 every epoch (stock adjust_lr, --lr_decay_epoch {})'.format(
            opt.lr, lr_decay_epoch - 1, lr_decay_epoch))
    else:
        print('  lr {} CONSTANT (no decay; --decay_rate/--decay_epoch are inert)'.format(opt.lr))
    if opt.clip <= 0:
        print('  gradient clipping: off (--clip {:g})'.format(opt.clip))
    if opt.val_path:
        print('  CHECKPOINT SELECTION: validation Dice only ({})'.format(os.path.realpath(opt.val_path)))
    if opt.eloc_arm:
        print('  ELOC arm {}: candidates={} aggregation={} (all scales; full-batch replay for max)'
              .format(opt.eloc_arm, *ELOC_ARMS[opt.eloc_arm]))
    if opt.fct and _fct_v2(opt):
        print('  FCT v2: flipped views supervised {}, consistency {} x {:.3f}{}, vflip {}, '
              'warmup {}, all scales {}, sub {}, grad_diag {}'.format(
                  bool(opt.fct_sup), opt.fct_loss, opt.fct_weight,
                  {0: '', 1: ' (boundary-weighted)', 2: ' (error-weighted)', 3: ' (error-gated)',
                   4: ' (boundary-weighted, error-gated)', 5: ' (relative-gated)',
                   6: ' (wrong pixels weighted 1 +/- p_o)',
                   7: ' (wrong pixels weighted 1 +/- p_o, label target)',
                   8: ' (lag-or-margin, a = {:g})'.format(opt.fct_lm_a)}[opt.fct_weit],
                  bool(opt.fct_vflip), opt.fct_warmup_iters, bool(opt.fct_all_scales),
                  opt.fct_sub or 'full batch', opt.grad_diag or 'off'))
        print('  FCT pulls: flipped views to the upright view {}, upright view to the best flipped view '
              '(--fct_up) {}'.format(
            'ON' if opt.fct_flip_pull else 'OFF', 'ON' if opt.fct_up else 'OFF'))
        if opt.fct_focal > 0 or opt.fct_pair_weight > 0:
            print('  FCT variants: focal consistency gamma {:g}, pull between the flipped views {:g}'.format(
                opt.fct_focal, opt.fct_pair_weight))
        if opt.fct_weight <= 0:
            print('  (consistency OFF: this is the supervised-flips control)')
        if opt.fct_up:
            print('  upright view also pulled toward the flip closest to the label where that '
                  'flip beats it (--fct_up 1)')
    elif opt.fct:
        print('  FCT consistency-only: weight {:.3f}, vflip {}, warmup {}, sub {}'.format(
            opt.fct_weight, bool(opt.fct_vflip), opt.fct_warmup_iters,
            opt.fct_sub or 'full batch'))
    else:
        print('  FCT: off')

    if opt.flip_control:
        print('  FLIPS-ONLY CONTROL: per optimizer step, {} pass(es) of {} different images (the loader '
              'serves {}), each turned at random to {}, each pass weighted 1/{}'.format(
                  opt.flip_passes, opt.batchsize, opt.flip_passes * opt.batchsize,
                  'upright / left-right / upside-down' if opt.orientations == 3 else
                  'one of the 8 exact symmetries of the square (flips and quarter turns)', opt.flip_passes))
    print('  weight EMA: {}'.format(opt.ema if opt.ema > 0 else 'off'))
    if opt.eval_every > 1:
        print('  evaluation every {} epochs'.format(opt.eval_every))
    if opt.save_indomain:
        print('  also kept: the epoch best on Kvasir + CVC-ClinicDB (PolypPVT_indomain.pth{})'.format(
            ', PolypPVT_ema_indomain.pth' if opt.ema > 0 else ''))

    state = {'best': 0.0, 'iter': 0, 'total_step': len(train_loader),
             'scaler': GradScaler(init_scale=1.0 if opt.smoke_steps else 65536.0) if opt.amp else None,
             'ema': None, 'ema_step': 0, 'best_ema': 0.0, 'best_in': 0.0, 'best_in_ema': 0.0,
             # --flip_control: orientations from their own generator, so the global RNG is untouched
             'flip_gen': torch.Generator().manual_seed(1000003 + max(opt.seed, 0))}
    if opt.ema > 0:
        state['ema'] = copy.deepcopy(model).eval()
        for _p in state['ema'].parameters():
            _p.requires_grad_(False)
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, opt.epoch):
        if lr_schedule is not None:
            lr_schedule(epoch)
        elif lr_decay_epoch > 0:
            adjust_lr(optimizer, opt.lr, epoch, 0.1, lr_decay_epoch)
        train(train_loader, model, optimizer, epoch, opt, state)
    if opt.flip_control:
        c = state.get('flip_counts', [0] * opt.orientations)
        if opt.orientations == 3:
            print('  flips-only control, orientations drawn: upright {}, left-right {}, upside-down {}'.format(*c))
        else:
            print('  flips-only control, orientations drawn (codes 0-7, 4 f + k): {}'.format(' '.join(map(str, c))))
    if opt.eloc_arm:
        print('ELOC completed arm {}: selection counts {}'.format(opt.eloc_arm, state.get('eloc_counts', 'mean')))
    print('Peak allocated GPU memory MiB: {:.2f}'.format(torch.cuda.max_memory_allocated() / 2**20))
    # run_seeds.sh looks for this line to tell a finished run from an interrupted one.
    print('=== training finished: {} epochs, best {} {:.4f}'.format(
        opt.epoch - 1, 'validation Dice' if opt.val_path else 'five-set mean', state['best']))

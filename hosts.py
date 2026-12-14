"""The models FCT can train (--host): Polyp-PVT and hosts from other papers.

A host says how to build its model, which of its outputs make the prediction, and the
paper's own supervised loss for one view. Train_noaug.py, Test_maps.py and flip_gap.py go
through it instead of assuming Polyp-PVT's two heads, so FCT is the same code on every
host and the vanilla arm keeps each paper's loss.

  polyppvt   Polyp-PVT (this repo). Heads P1, P2; prediction P1 + P2; loss: the
             structure loss on each head.
  pranetv2   PraNet-V2 on Res2Net-50 (Hu et al., arXiv 2504.10986). Four foreground and
             four background maps; prediction: the sum of the foreground maps, as in its
             MyTest_med.py; loss: its foreground/background structure loss on each pair,
             as in its MyTrain_med.py.
  asgnet     ASGNet on PVTv2-b3 (Sun et al., IEEE TCSVT 2026). Four deep-supervision
             maps, the final map (the prediction, as in its Test.py) and four edge maps;
             loss: its structure, edge-Dice and uncertainty terms; its own data loader
             (with edges and augmentation) and learning-rate schedule, as in its
             Train_PS_R_PVTV3_edge1_new1.py.
  sam2unet   SAM2-UNet on SAM2's Hiera-L (Xiong et al., Visual Intelligence 2026): the
             encoder frozen with adapters, a U-Net decoder. Three maps; prediction: the
             first, as in its test.py; loss: the structure loss on each, as in its
             train.py; its own data loader (random horizontal and vertical flips) and
             cosine schedule. The paper's polyp recipe: AdamW 1e-3, weight decay 5e-4,
             batch 12, 20 epochs, scales {1, 1.25} (run_1288.sh sets these).
  wdnet      WDNet (MICCAI 2025): a wavelet-input CNN trained from scratch. Its loader's
             grey -> db2 wavelet -> 128 x 128 bands runs inside the model, on the GPU, so a
             flipped view is the transform of the flipped image; one two-class map;
             prediction: polyp minus background logit; loss: its cross-entropy. Its recipe:
             AdamW 6e-5, weight decay 0.05, batch 8, 50 epochs, one scale, warmup + cosine.

No code from these papers is copied here: --host_root points at your own clone, and the
model (and ASGNet's and SAM2-UNet's data loaders) is imported from it unchanged;
setup_hosts.sh clones each at the commit this was tested on.

  python hosts.py        # build each host and run one forward (on the GPU if there is one)
"""
import os
import sys
import math
import argparse
import functools
import contextlib
import types
import importlib
import subprocess

import numpy as np
import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
# Module names the hosts share with this repo: its packages lib and utils, and its data
# folder dataset (SAM2-UNet keeps its loader in dataset.py).
_CLASH = ('lib', 'utils', 'dataset')
ROOTS = {'pranetv2': '../PraNet-V2/binary_seg', 'asgnet': '../ASGNet/ASGNet_26_TCSVT',
         'sam2unet': '../SAM2-UNet', 'wdnet': '../WDNet'}
COMMITS = {'pranetv2': 'ca08522ae77cbda6c5056609e7951b502dbb08f2',
           'asgnet': '97c4e746e94bb6a184a14775b771226eed88c3e2',
           'sam2unet': '01598e5e9912ffb23f965ecbebf4d1dfecbaa56e',
           'wdnet': '7edc0ddfa4fa28ed91e94f19ddc8fa47fb3f48e7'}


def _boundary_weight(mask):
    """The stock structure_loss weight: 1 in flat regions, up to 6 near a boundary."""
    return 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)


def structure_loss(pred, mask):
    """Unchanged from the stock repo; ASGNet's training script has the same one.

    Note the stock `reduce='none'`: `reduce` is the old boolean argument and the
    string counts as true, so the BCE term comes back as a scalar mean and
    `weit` has NO effect on it (it still weights the IoU term). Every arm, and
    the released checkpoint, share this, so it is deliberately left as is.
    """
    weit = _boundary_weight(mask)
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduce='none')
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))

    pred = torch.sigmoid(pred)
    inter = ((pred * mask) * weit).sum(dim=(2, 3))
    union = ((pred + mask) * weit).sum(dim=(2, 3))
    wiou = 1 - (inter + 1) / (union - inter + 1)
    return (wbce + wiou).mean()


def structure_loss_fgbg(pred, pred_bg, mask_fg, mask_bg):
    """PraNet-V2's loss for one pair of maps, as in its MyTrain_med.py.

    The boundary-weighted BCE and IoU of the foreground map, plus 0.8 x the
    boundary-weighted BCE of the background map against 1 - y. Unlike the stock
    loss above, its BCE really is weighted (reduction='none').
    """
    weit = _boundary_weight(mask_fg)
    wbce = F.binary_cross_entropy_with_logits(pred, mask_fg, reduction='none')
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))
    wbce2 = F.binary_cross_entropy_with_logits(pred_bg, mask_bg, reduction='none')
    wbce2 = (weit * wbce2).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))

    pred = torch.sigmoid(pred)
    inter = ((pred * mask_fg) * weit).sum(dim=(2, 3))
    union = ((pred + mask_fg) * weit).sum(dim=(2, 3))
    wiou = 1 - (inter + 1) / (union - inter + 1)
    return (wbce + wiou + 0.8 * wbce2).mean()


def asgnet_dice(predict, target):
    """ASGNet's edge loss, dice_loss in its training script (on the edge maps as they come)."""
    smooth = 1
    p = 2
    valid_mask = torch.ones_like(target)
    predict = predict.contiguous().view(predict.shape[0], -1)
    target = target.contiguous().view(target.shape[0], -1)
    valid_mask = valid_mask.contiguous().view(valid_mask.shape[0], -1)
    num = torch.sum(torch.mul(predict, target) * valid_mask, dim=1) * 2 + smooth
    den = torch.sum((predict.pow(p) + target.pow(p)) * valid_mask, dim=1) + smooth
    loss = 1 - num / den
    return loss.mean()


def asgnet_ual(seg_logits):
    """ASGNet's uncertainty loss, cal_ual in its utils/utils.py: low where the
    prediction is confident either way."""
    sigmoid_x = seg_logits.sigmoid()
    loss_map = 1 - (2 * sigmoid_x - 1).abs().pow(2)
    return loss_map.mean()


def asgnet_ual_coef(progress):
    """ASGNet's get_coef(i / total_step, 'cos'): its weight on the uncertainty loss, rising
    from 0 to 1 over every epoch (i counts the batches of the epoch)."""
    return (1 - np.cos(progress * np.pi)) / 2


def _import_from(root, name):
    """Import module `name` (for example 'lib.networks') from the clone at `root`.

    The hosts keep their code in packages called lib and utils, as this repo does.
    While a host module is imported, this repo's packages are taken out of
    sys.modules and its folder off sys.path, so `from lib.x import y` inside the
    host finds the host's own files. Afterwards the host's modules are kept under a
    private name and this repo's are put back.
    """
    root = os.path.abspath(root)
    ours = {k: sys.modules.pop(k) for k in list(sys.modules) if k.split('.')[0] in _CLASH}
    path = sys.path[:]
    sys.path[:] = [root] + [p for p in path if os.path.realpath(p or os.curdir) != _HERE]
    importlib.invalidate_caches()
    try:
        return importlib.import_module(name)
    finally:
        tag = '_host_{}:'.format(os.path.basename(root))
        for k in [k for k in sys.modules if k.split('.')[0] in _CLASH]:
            sys.modules[tag + k] = sys.modules.pop(k)
        sys.modules.update(ours)
        sys.path[:] = path
        importlib.invalidate_caches()


def clone_commit(root):
    """The commit checked out in the clone at `root`, or None if git cannot tell."""
    try:
        return subprocess.run(['git', '-C', root, 'rev-parse', 'HEAD'], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


class PolypPVTHost:
    """Polyp-PVT, the model the rest of this repo was written for."""
    name, paper = 'polyppvt', 'Polyp-PVT (this repo)'
    weights = './pretrained_pth/pvt_v2_b2.pth'     # hard-coded in PolypPVT.__init__
    module = None                                  # the clone file the model comes from
    n_extra = 0           # further targets sup_loss takes after the mask (ASGNet: its edges)
    loader_note = None    # what the host's own training loader does, when it has one
    lr_note = None        # how the learning rate moves, when the host has its own schedule
    progress = 0.0        # this batch's place in the epoch, set by Train_noaug.py

    def __init__(self, root=None):
        self.root = None if root is None else os.path.abspath(os.path.expanduser(root))

    def build(self):
        from lib.pvt import PolypPVT
        return PolypPVT()

    def train_loader(self, opt):
        """The paper's own training loader, or None for this repo's (Resize, ToTensor,
        Normalize; no augmentation)."""
        return None

    def lr_schedule(self, optimizer, opt):
        """A function of the epoch that sets the learning rate as the paper's script
        does, or None for the stock constant rate."""
        return None

    def heads(self, out):
        """The model's outputs as a list of logit maps, all at the input size."""
        return list(out)

    def logit(self, heads):
        """The prediction as a logit map: the sum of the heads, as at test time."""
        z = heads[0]
        for h in heads[1:]:
            z = z + h
        return z

    def sup_loss(self, heads, gts, *extra):
        """The paper's supervised loss for one view: the structure loss on each head."""
        loss = structure_loss(heads[0], gts)
        for h in heads[1:]:
            loss = loss + structure_loss(h, gts)
        return loss

    def view(self, model, f):
        """Context for a forward of the view f(x) (f flips the image; None = upright). Hosts
        whose forward draws spatial noise flip it to match the view (WDNet); others ignore it."""
        return contextlib.nullcontext()

    def set_drop_path(self, model, rate):
        """Stochastic depth of the PVTv2 backbone; returns the rate now in effect."""
        model.backbone.reset_drop_path(rate)
        return rate

    def preflight(self, opt=None):
        """Fail now with a clear message rather than after the data loads."""
        if self.module and not os.path.isfile(os.path.join(self.root or '', self.module)):
            raise FileNotFoundError(
                '{} not found under {} -- point --host_root at your clone of the {} code '
                '(setup_hosts.sh makes one)'.format(self.module, self.root, self.paper))
        if self.weights and not os.path.isfile(self.weights):
            raise FileNotFoundError(
                'Missing backbone weights at {} -- the model hardcodes this path and will '
                'crash on construction{}.'.format(
                    self.weights, '' if self.module is None else ' (setup_hosts.sh puts it there)'))

    def describe(self):
        if self.module is None:
            return self.paper
        c, tested = clone_commit(self.root), COMMITS[self.name]
        return '{} from {} at {} ({})'.format(
            self.paper, self.root, (c or 'unknown')[:7],
            'the tested commit' if c == tested else '!! NOT the tested commit ' + tested[:7])


class PraNetV2Host(PolypPVTHost):
    """PraNet-V2 (Res2Net-50): four foreground maps, summed at test time, and four
    background maps; each pair is trained with its foreground/background loss."""
    name, paper = 'pranetv2', 'PraNet-V2, Res2Net-50 (Hu et al., arXiv 2504.10986)'
    module = 'lib/pranet.py'
    res2net = 'res2net50_v1b_26w_4s-3cf99910.pth'   # Res2Net-50's ImageNet weights

    def __init__(self, root=None):
        super().__init__(root)
        self.weights = os.path.join(self.root or '', 'models', self.res2net)   # where its README puts them

    def build(self):
        pranet = _import_from(self.root, 'lib.pranet')
        # Its Res2Net_v1b.py loads '../models/<file>' relative to the working directory;
        # from <root>/models that is the file above, wherever training was started.
        here = os.getcwd()
        os.chdir(os.path.dirname(self.weights))
        try:
            return pranet.PraNet_V2(num_class=1)        # as in MyTrain_med.py
        finally:
            os.chdir(here)

    def logit(self, heads):
        return heads[0] + heads[1] + heads[2] + heads[3]   # MyTest_med.py: p2 + p3 + p4 + p5

    def sup_loss(self, heads, gts, *extra):
        # MyTrain_med.py: loss5 .. loss2 on the map pairs 2 .. 5, summed as loss2 + loss3 + loss4 + loss5
        fg, bg, mask_bg = heads[:4], heads[4:], 1 - gts
        loss = structure_loss_fgbg(fg[3], bg[3], gts, mask_bg)
        for k in (2, 1, 0):
            loss = loss + structure_loss_fgbg(fg[k], bg[k], gts, mask_bg)
        return loss

    def set_drop_path(self, model, rate):
        return None                                        # Res2Net has no stochastic depth


class ASGNetHost(PolypPVTHost):
    """ASGNet (PVTv2-b3): maps p0, f4, f3, f2 (deep supervision), f1 (the prediction) and
    edge maps e2, e3, e4, e1, trained with its own loss, data loader and schedule.

    Its training script runs one scale at 352, batch 40, Adam 1e-4, 80 epochs (the loop
    runs 79), in full precision: its FFT blocks cannot run in half precision at these
    feature sizes. Its backbone is built without stochastic depth.
    """
    name, paper = 'asgnet', 'ASGNet, PVTv2-b3 (Sun et al., IEEE TCSVT 2026)'
    weights = './pretrained_pth/pvt_v2_b3.pth'
    module = 'lib/Network_PVTV3_PS_edge_1_new.py'
    n_extra = 1
    loader_note = ("ASGNet's own loader (its utils/data_val.py): random horizontal flip, crop, "
                   "rotation, colour and label noise; edges from <train_path>/edges")
    lr_note = ('reset to --lr every epoch, then CosineAnnealingLR(T_max=20, eta_min=1e-7).step(), '
               'as in its training script')

    def build(self):
        net = _import_from(self.root, 'lib.Network_PVTV3_PS_edge_1_new')
        # Its Network.__init__ loads '/pvt_v2_b3.pth' from the filesystem root; read ours instead.
        load, weights = torch.load, os.path.abspath(self.weights)

        def redirected(f, *a, **k):
            return load(weights if f == '/pvt_v2_b3.pth' else f, *a, **k)
        torch.load = redirected
        try:
            return net.Network(channels=96)               # as in its training script
        finally:
            torch.load = load

    def logit(self, heads):
        return heads[4]                                   # Test.py: result[4]

    def sup_loss(self, heads, gts, edges):
        # Its train(): the terms in its order, the uncertainty weight from this batch's place in the epoch
        ual_loss = asgnet_ual(heads[4]) * asgnet_ual_coef(self.progress)
        loss_init = structure_loss(heads[0], gts) * 0.0625 + structure_loss(heads[1], gts) * 0.125 + \
            structure_loss(heads[2], gts) * 0.25 + structure_loss(heads[3], gts) * 0.5
        loss_final = structure_loss(heads[4], gts)
        loss_edge = asgnet_dice(heads[5], edges) * 0.0625 + asgnet_dice(heads[6], edges) * 0.125 + \
            asgnet_dice(heads[7], edges) * 0.25 + asgnet_dice(heads[8], edges) * 0.5
        return loss_init + loss_final + loss_edge + 2 * ual_loss

    def set_drop_path(self, model, rate):
        model.shared_encoder.reset_drop_path(rate)
        return rate

    def train_loader(self, opt):
        data = _import_from(self.root, 'utils.data_val')
        root = os.path.join(opt.train_path, '')
        return data.get_loader(image_root=root + 'images/', gt_root=root + 'masks/',
                               edge_root=root + 'edges/', batchsize=opt.batchsize,
                               trainsize=opt.trainsize, num_workers=8)

    def lr_schedule(self, optimizer, opt):
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=20, eta_min=1e-7)

        def at_epoch(epoch):
            for group in optimizer.param_groups:          # its adjust_lr(optimizer, lr, epoch, 0.1, 80)
                group['lr'] = 0.1 ** (epoch // 80) * opt.lr
            cosine.step()
        return at_epoch

    def preflight(self, opt=None):
        super().preflight(opt)
        if opt is not None:
            n_img = len(os.listdir(os.path.join(opt.train_path, 'images')))
            d = os.path.join(opt.train_path, 'edges')
            n_edge = len(os.listdir(d)) if os.path.isdir(d) else 0
            if n_edge != n_img:
                raise FileNotFoundError('{} has {} edge maps for {} images: run python make_edges.py '
                                        '(setup_hosts.sh does)'.format(d, n_edge, n_img))


class _Pairs(torch.utils.data.Dataset):
    """A dataset of {'image', 'label'} dicts (SAM2-UNet's) served as (image, mask) pairs,
    the order Train_noaug.py unpacks."""

    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        d = self.ds[i]
        return d['image'], d['label']


class SAM2UNetHost(PolypPVTHost):
    """SAM2-UNet (SAM2's Hiera-L, frozen, with an adapter in each block): maps out, out1,
    out2, all at the input size; out is the prediction (its test.py); loss: the structure
    loss on each, summed, as in its train.py (the inherited sup_loss).

    Its train.py: AdamW 1e-3, weight decay 5e-4, batch 12, 20 epochs, cosine decay to 1e-7
    stepped once per epoch, no gradient clipping, full precision, its FullDataset (resize,
    random horizontal and vertical flips). Its paper adds, for polyps, multi-scale training
    at {1, 1.25}. Hiera-L is built without stochastic depth.
    """
    name, paper = 'sam2unet', 'SAM2-UNet, SAM2 Hiera-L (Xiong et al., Visual Intelligence 2026)'
    weights = './pretrained_pth/sam2_hiera_large.pt'   # SAM2 (not SAM2.1) Hiera-L, as its README asks
    module = 'SAM2UNet.py'
    loader_note = ("SAM2-UNet's own loader (its dataset.py FullDataset): resize to --trainsize, "
                   "random horizontal and vertical flips (p = 0.5 each)")
    lr_note = ('CosineAnnealingLR(T_max = the epochs run, eta_min=1e-7), stepped once per epoch, '
               'as in its train.py')

    def build(self):
        # Its sam2 package builds the model through hydra from the sam2_configs package;
        # import that while the clone is on the path, so hydra still finds it afterwards.
        _import_from(self.root, 'sam2_configs')
        mod = _import_from(self.root, 'SAM2UNet')
        build_sam2 = mod.build_sam2
        # build_sam2 moves the model to 'cuda' unless told otherwise: build it on the CPU
        # when there is no GPU (the CPU test); Train_noaug.py moves it to the GPU anyway.
        mod.build_sam2 = functools.partial(
            build_sam2, device='cuda' if torch.cuda.is_available() else 'cpu')
        try:
            # Without the SAM2 weights (inference, which loads a trained checkpoint over the
            # whole model, or the CPU test) the encoder starts random; preflight() stops a
            # training run that would start that way.
            return mod.SAM2UNet(self.weights if os.path.isfile(self.weights) else None)
        finally:
            mod.build_sam2 = build_sam2

    def logit(self, heads):
        return heads[0]                                   # test.py: res, _, _ = model(image)

    def set_drop_path(self, model, rate):
        return None                                       # Hiera-L is built without stochastic depth

    def train_loader(self, opt):
        data = _import_from(self.root, 'dataset')
        root = os.path.join(opt.train_path, '')
        ds = data.FullDataset(root + 'images/', root + 'masks/', opt.trainsize, mode='train')
        # FullDataset pairs images and masks by sorted position, not by name: make sure the
        # two lists name the same images, or every pair would be silently wrong.
        stem = lambda p: os.path.splitext(os.path.basename(p))[0]
        if [stem(p) for p in ds.images] != [stem(p) for p in ds.gts]:
            raise FileNotFoundError('{}images and {}masks do not hold the same file names, so '
                                    "SAM2-UNet's loader would pair them wrongly".format(root, root))
        return torch.utils.data.DataLoader(_Pairs(ds), batch_size=opt.batchsize, shuffle=True,
                                           num_workers=8)       # as in its train.py

    def lr_schedule(self, optimizer, opt):
        # Its CosineAnnealingLR(optim, args.epoch, eta_min=1.0e-7), stepped after each epoch,
        # in closed form: epoch e (1, 2, ...) trains at eta_min + (lr - eta_min)(1 + cos(pi (e - 1) / T)) / 2
        # with T the number of epochs, here the epochs the loop runs (opt.epoch - 1).
        base, eta_min, t_max = opt.lr, 1e-7, max(opt.epoch - 1, 1)

        def at_epoch(epoch):
            lr = eta_min + (base - eta_min) * (1 + math.cos(math.pi * (epoch - 1) / t_max)) / 2
            for group in optimizer.param_groups:
                group['lr'] = lr
        return at_epoch

    def preflight(self, opt=None):
        super().preflight(opt)
        try:
            import hydra, omegaconf                     # noqa: F401  (its sam2 package needs them)
        except ImportError:
            raise ImportError('SAM2-UNet builds its model through hydra: pip install hydra-core==1.3.2 '
                              '(setup_hosts.sh does)')
        if tuple(int(v) for v in torch.__version__.split('+')[0].split('.')[:2]) < (2, 0):
            raise RuntimeError('SAM2-UNet needs PyTorch >= 2.0 (its requirements.txt pins 2.4); '
                               'this is ' + torch.__version__)


def _wdnet_diffusion_forward(block, x, state):
    """WDNet's DiffusionBlock.forward (models/Wavelet.py at the tested commit), with its noise
    flipped by the current view's dims: the same draws from the RNG, in the same order."""
    for layer in block.noise_layers:
        noise = torch.randn_like(x)
        if state['dims']:
            noise = noise.flip(state['dims'])
        if state['record'] is not None:
            state['record'].append(noise.detach())
        x = x + noise * 0.1
        x = layer(x)
    x = block.channel_project(x)
    return x


class _WDNetFront(torch.nn.Module):
    """WDNet with its input pipeline moved onto the GPU: an RGB batch in, two-class logits out.

    WDNet does not see the image. Its data loader (dataloader/Polyp_Benchmark.py and
    custom_transforms.py) turns each image into two inputs:
      1. grey = cv2 BGR2GRAY of the image AFTER its BGR -> RGB conversion, so the weights
         0.299, 0.587, 0.114 fall on B, G, R (kept as it is: it is the input WDNet trains on)
      2. LL, (LH, HL, HH) = pywt.dwt2(grey, 'db2'), each band min-max scaled to [0, 1]
      3. low = LL; high = LH + HL + HH, min-max scaled again
      4. both resized to 128 x 128 (cv2 INTER_LINEAR) and normalised with its config's
         Low_mean/std and High_mean/std
    and its seg_network upsamples the output to the label size.

    Done here, on the image the shared loader serves, a flipped view is the wavelet
    transform OF THE FLIPPED IMAGE, exactly. db2 is not symmetric, so flipping the wavelet
    bands instead would only approximate it; this is why the transform cannot stay in
    a data loader once FCT flips the image inside the training step. The DWT below
    matches pywt.dwt2(.., 'db2') (mode 'symmetric') to rounding (python hosts.py
    --hosts wdnet checks it). Differences from its loader: the transform runs on the
    352 x 352 image of the shared loader instead of the original-size image, in float
    rather than on cv2's rounded uint8 grey.

    Its decoder adds Gaussian noise (0.1 randn) to the features at every forward, in
    training and at test time alike. Two changes make that noise follow the view, so FCT and
    the flip gap measure the network and not the noise:
      * the noise is flipped with the view: in a forward of f(x) (WDNetHost.view, set by
        Train_noaug.py's flipped passes and by flip_gap.py), each DiffusionBlock draws its
        noise as before and flips it by f. With --fct_sync_rng restoring the RNG for each
        view, a flipped view's noise is then the upright view's noise, flipped, as its
        features are. The upright forward, and so the vanilla model, is unchanged.
      * in eval() mode the noise is drawn from a fixed seed (the global RNG is left
        untouched), so a prediction is the same every time it is made.
    The wavelet front end runs in full precision under --amp.
    """
    MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)   # the shared loader's Normalize
    GREY = (0.114, 0.587, 0.299)                               # on R, G, B (see 1. above)
    LOW, HIGH = (0.307456, 0.204696), (0.441678, 0.056673)     # its config/Polyp_Benchmark.yaml
    SIZE, EVAL_SEED = 128, 0

    def __init__(self, net):
        super().__init__()
        self.net = net
        import pywt
        w = pywt.Wavelet('db2')
        rev = lambda f: torch.tensor(list(f)[::-1], dtype=torch.float32)
        self.register_buffer('lo', rev(w.dec_lo), persistent=False)
        self.register_buffer('hi', rev(w.dec_hi), persistent=False)
        self.register_buffer('mean', torch.tensor(self.MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer('std', torch.tensor(self.STD).view(1, 3, 1, 1), persistent=False)
        self.register_buffer('grey', torch.tensor(self.GREY).view(1, 3, 1, 1), persistent=False)
        # the view's flip dims for the decoder noise (None = upright); a plain dict, not a
        # module attribute, so the blocks can share it without registering the front as a child
        self.noise = {'dims': None, 'record': None}
        blocks = [m for m in net.modules() if type(m).__name__ == 'DiffusionBlock']
        if not blocks or not all(hasattr(b, 'noise_layers') and hasattr(b, 'channel_project') for b in blocks):
            raise RuntimeError('WDNet DiffusionBlock not as at the tested commit')
        for b in blocks:
            b.forward = types.MethodType(functools.partial(_wdnet_diffusion_forward, state=self.noise), b)

    def _dwt1(self, x, dim):
        """One level of the db2 DWT along the last (dim -1) or second-to-last axis:
        half-sample symmetric extension by 3, then the odd outputs of the convolution."""
        p = self.lo.numel() - 1
        if dim == -1:
            x = torch.cat([x[..., :p].flip(-1), x, x[..., -p:].flip(-1)], -1)
            shape, take = (1, 1, 1, -1), (Ellipsis, slice(1, None, 2))
        else:
            x = torch.cat([x[..., :p, :].flip(-2), x, x[..., -p:, :].flip(-2)], -2)
            shape, take = (1, 1, -1, 1), (Ellipsis, slice(1, None, 2), slice(None))
        return (F.conv2d(x, self.lo.view(shape))[take], F.conv2d(x, self.hi.view(shape))[take])

    @staticmethod
    def _minmax(t):
        lo = t.amin(dim=(2, 3), keepdim=True)
        hi = t.amax(dim=(2, 3), keepdim=True)
        return (t - lo) / (hi - lo).clamp(min=1e-12)

    def inputs(self, x):
        """The two WDNet inputs (low, high), each B x 1 x 128 x 128, from a normalised RGB batch."""
        with torch.autocast(device_type=x.device.type, enabled=False):
            return self._inputs(x.float())

    def _inputs(self, x):
        x = x * self.std + self.mean                         # back to [0, 1] RGB
        g = (x * self.grey).sum(1, keepdim=True)
        l, h = self._dwt1(g, -1)
        ll, lh = self._dwt1(l, -2)
        hl, hh = self._dwt1(h, -2)
        low = self._minmax(ll)
        high = self._minmax(self._minmax(lh) + self._minmax(hl) + self._minmax(hh))
        size = (self.SIZE, self.SIZE)
        low = F.interpolate(low, size=size, mode='bilinear', align_corners=False)
        high = F.interpolate(high, size=size, mode='bilinear', align_corners=False)
        return (low - self.LOW[0]) / self.LOW[1], (high - self.HIGH[0]) / self.HIGH[1]

    def forward(self, x):
        low, high = self.inputs(x)
        if self.training:
            out = self.net(low, high)
        else:
            with torch.random.fork_rng(devices=[x.device] if x.is_cuda else []):
                torch.manual_seed(self.EVAL_SEED)
                out = self.net(low, high)
        # its seg_network: F.interpolate(out, size=label size, mode='bilinear', align_corners=False)
        return [F.interpolate(out, size=x.shape[-2:], mode='bilinear', align_corners=False)]


class WDNetHost(PolypPVTHost):
    """WDNet (Wang et al., MICCAI 2025): a wavelet-input CNN trained from scratch (no
    pretrained weights), one two-class output map. Prediction: the polyp logit minus the
    background logit (its sigmoid is the softmax polyp probability it is scored on);
    loss: cross-entropy on the two classes, as in its models/build.py training_step.

    Its train.py with config/Polyp_Benchmark.yaml: AdamW 6e-5, weight decay 0.05, batch 8,
    50 epochs, one scale, no augmentation, no gradient clipping, full precision; per-step
    linear warmup over 5 epochs from 1e-6 x lr, then its WarmupCosineAnnealingLR (below).
    It selected checkpoints on the test sets' IoU every 5 epochs; here, as for every host,
    the best five-set epoch, evaluated every epoch.
    """
    name, paper = 'wdnet', 'WDNet, wavelet CNN from scratch (MICCAI 2025)'
    weights = None                                      # trained from scratch
    module = 'models/Wavelet.py'
    lr_note = ('per step: linear warmup over 5 epochs from 1e-6 x lr, then its '
               'WarmupCosineAnnealingLR, as in its util/scheduler.py')
    WARMUP_EPOCHS, WARMUP_RATIO = 5, 1e-6               # its config: warmup_epoch 5, warmup_ratio 0.000001

    def build(self):
        wavelet = _import_from(self.root, 'models.Wavelet')
        return _WDNetFront(wavelet.WaveletNet(in_channels=1, num_classes=2))   # its build_model

    def heads(self, out):
        return list(out)                                # one map: B x 2 x H x W, background and polyp

    def logit(self, heads):
        return heads[0][:, 1:2] - heads[0][:, 0:1]

    def sup_loss(self, heads, gts, *extra):
        self._set_lr()
        return F.cross_entropy(heads[0].float(), (gts[:, 0] > 0.5).long())

    def set_drop_path(self, model, rate):
        return None

    @contextlib.contextmanager
    def view(self, model, f):
        """Flip the decoder noise by f during this forward: f's dims are read off its action
        on a 2 x 2 probe, so any flip function will do."""
        dims = None
        if f is not None:
            probe = torch.arange(4.0).view(1, 1, 2, 2)
            out = f(probe)
            for d in ([-1], [-2], [-2, -1]):
                if torch.equal(out, probe.flip(d)):
                    dims = d
            if dims is None and not torch.equal(out, probe):
                raise ValueError('WDNet views are flips; this f is not one')
        front = model.module if hasattr(model, 'module') else model
        old = front.noise['dims']
        front.noise['dims'] = dims
        try:
            yield
        finally:
            front.noise['dims'] = old

    def lr_at(self, step, steps_per_epoch, epochs, base):
        """Its WarmupCosineAnnealingLR at optimizer step `step` (0, 1, ...), in closed form.
        Warmup: base (1 - (1 - step / W)(1 - r)) for step <= W = 5 epochs of steps. After it,
        torch's recursive CosineAnnealingLR with T_max = (epochs - 5) epochs of steps and
        last_epoch counting from 0 (warmup included), started from base at step W:
        base (1 + cos(pi step / T)) / (1 + cos(pi W / T)). Past step T it rises again, as
        its scheduler does (to ~3% of base at the last step of 50 epochs)."""
        w = self.WARMUP_EPOCHS * steps_per_epoch
        t_max = (epochs - self.WARMUP_EPOCHS) * steps_per_epoch
        if step <= w:
            return base * (1 - (1 - step / w) * (1 - self.WARMUP_RATIO))
        return base * (1 + math.cos(math.pi * step / t_max)) / (1 + math.cos(math.pi * w / t_max))

    def lr_schedule(self, optimizer, opt):
        """Per-step rate: at_epoch records the epoch, and _set_lr (called from sup_loss, which
        every training step calls before its optimizer step; it is idempotent within a step)
        sets the rate from this batch's place in the epoch (self.progress, set by
        Train_noaug.py for each batch). Needs one scale (--multiscale 0)."""
        self._sched = {'optimizer': optimizer, 'base': opt.lr, 'epochs': opt.epoch - 1, 'epoch': 1,
                       'steps': None}

        def at_epoch(epoch):
            self._sched['epoch'] = epoch
        return at_epoch

    def _set_lr(self):
        s = getattr(self, '_sched', None)
        if s is None or not torch.is_grad_enabled():
            return
        if s['steps'] is None:
            s['steps'] = self.steps_per_epoch
        i = int(round(self.progress * s['steps']))      # this batch, 1 .. steps
        step = (s['epoch'] - 1) * s['steps'] + (i - 1)
        lr = self.lr_at(step, s['steps'], s['epochs'], s['base'])
        for group in s['optimizer'].param_groups:
            group['lr'] = lr

    steps_per_epoch = None          # set by preflight from the training set and batch size

    def preflight(self, opt=None):
        super().preflight(opt)
        try:
            import pywt                                    # noqa: F401
        except ImportError:
            raise ImportError('WDNet takes wavelet bands: pip install PyWavelets')
        if opt is not None:
            if opt.multiscale or (opt.size_rates and list(opt.size_rates) != [1.0]):
                raise SystemExit('WDNet trains at one scale: pass --multiscale 0')
            n_img = len(os.listdir(os.path.join(opt.train_path, 'images')))
            self.steps_per_epoch = math.ceil(n_img / opt.batchsize)   # the shared loader keeps the last batch


HOSTS = {h.name: h for h in (PolypPVTHost, PraNetV2Host, ASGNetHost, SAM2UNetHost, WDNetHost)}


def get_host(name='polyppvt', root=None):
    """The host called `name`; `root` is its clone (default ROOTS[name], beside this repo)."""
    if name not in HOSTS:
        raise ValueError('unknown host {!r}; choose from {}'.format(name, ', '.join(sorted(HOSTS))))
    return HOSTS[name](root if root is not None else ROOTS.get(name))


def wdnet_input_check(model, seed=0):
    """Max abs difference between _WDNetFront.inputs and WDNet's own loader transform
    (custom_transforms.py: cv2 BGR2GRAY on the RGB array, pywt.dwt2 db2, min-max, merge,
    cv2.resize 128 INTER_LINEAR, its normalisation) on one random image."""
    import cv2
    import pywt
    rgb = np.random.RandomState(seed).rand(352, 352, 3).astype(np.float32)
    grey = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY).astype(np.float64)
    ll, (lh, hl, hh) = pywt.dwt2(grey, 'db2')
    mm = lambda a: (a - a.min()) / (a.max() - a.min())
    ref = [cv2.resize(b, (128, 128), interpolation=cv2.INTER_LINEAR)
           for b in (mm(ll), mm(mm(lh) + mm(hl) + mm(hh)))]
    ref = [(ref[0] - _WDNetFront.LOW[0]) / _WDNetFront.LOW[1],
           (ref[1] - _WDNetFront.HIGH[0]) / _WDNetFront.HIGH[1]]
    dev = next(model.parameters()).device
    x = torch.tensor(rgb).permute(2, 0, 1)[None].to(dev)
    x = (x - model.mean) / model.std
    with torch.no_grad():
        got = model.inputs(x)
    return max(float(np.abs(g[0, 0].cpu().numpy() - r).max()) for g, r in zip(got, ref))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Build each host and run one forward (on the GPU '
                                                 'if there is one), to check a setup before a long run.')
    parser.add_argument('--hosts', nargs='+', default=['pranetv2', 'asgnet', 'sam2unet'],
                        choices=sorted(HOSTS))
    for _name, _root in ROOTS.items():
        parser.add_argument('--{}_root'.format(_name), default=_root)
    opt = parser.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    failed = False
    for name in opt.hosts:
        host = get_host(name, getattr(opt, name + '_root', None))
        try:
            host.preflight()
            model = host.build().to(dev).eval()
            with torch.no_grad():
                heads = host.heads(model(torch.zeros(1, 3, 352, 352, device=dev)))
                gts = torch.zeros(1, 1, 352, 352, device=dev)
                loss = host.sup_loss(heads, gts, *[gts] * host.n_extra)
                z = host.logit(heads)
            print('ok    {:<9s} {} maps of {}, prediction {}, loss {:.4f}'.format(
                name, len(heads), tuple(heads[0].shape), tuple(z.shape), float(loss)))
            print('      ' + host.describe())
            if name == 'wdnet':
                err = wdnet_input_check(model)
                print('      wavelet inputs vs its loader (pywt + cv2): max error {:.1e}'.format(err))
                if err > 1e-3:
                    raise RuntimeError('the GPU wavelet front end does not match its loader')
        except Exception as e:                       # report every host, then fail
            failed = True
            print('FAIL  {:<9s} {}: {}'.format(name, type(e).__name__, e))
    sys.exit(1 if failed else 0)

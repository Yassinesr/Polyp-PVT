"""Training-time error recovery screen; no extra inference parameters.

Selection is detached and uses GT only during training. The same class-wise
budget and auxiliary BCE apply in both arms. Ordinary hard mining ranks each
view independently; persistent mining ranks the minimum signed error across
aligned I/H/V views (a pixel is truly shared wrong only if every margin > 0).
"""
import torch
import torch.nn.functional as F

WEIGHT = .25
WARMUP_EPOCHS = 3
CLASS_FRACTION = .10
IMAGE_CAP = .02


def margins(logits, gt):
    # Positive iff the signed logit is wrong (except exact zero ties).
    return logits.detach().float() * (1 - 2 * (gt >= .5).float())


def select(score, gt):
    s = score.flatten(1)
    y = (gt >= .5).flatten(1)
    cap = max(1, int(IMAGE_CAP * s.shape[1]))
    masks = []
    for cls in (False, True):
        valid = y == cls
        n = valid.sum(1)
        k = torch.ceil(n.float() * CLASS_FRACTION).long().clamp(max=cap)
        # Constant upper bound, no GPU -> CPU synchronization in the hot path.
        idx = s.masked_fill(~valid, -torch.inf).topk(cap, dim=1, sorted=True).indices
        take = torch.arange(cap, device=s.device)[None] < k[:, None]
        mask = torch.zeros_like(valid).scatter_(1, idx, take)
        masks.append(mask.reshape_as(gt))
    return tuple(masks)


def choose_masks(aligned_logits, gt, mode):
    scores = [margins(z, gt) for z in aligned_logits]
    if mode == 'hard':
        return [select(s, gt) for s in scores]
    if mode == 'persistent':
        mask = select(torch.stack(scores).amin(0), gt)
        return [mask] * len(scores)
    raise ValueError(mode)


def recovery_loss(logit, gt, masks):
    # FP32 for AMP safety; retain the original soft target at resized edges.
    bce = F.binary_cross_entropy_with_logits(logit.float(), gt.float(), reduction='none')
    sums = []
    exists = []
    for mask in masks:
        n = mask.flatten(1).sum(1)
        sums.append((bce * mask).flatten(1).sum(1) / n.clamp_min(1))
        exists.append(n > 0)
    count = exists[0].float() + exists[1].float()
    return ((sums[0] + sums[1]) / count.clamp_min(1)).mean()


def self_test():
    gt = torch.zeros(2,1,10,10)
    gt[0,0,:5] = 1
    gt[1] = 1
    z = [torch.randn_like(gt) for _ in range(3)]
    for mode in ('hard','persistent'):
        selected = choose_masks(z, gt, mode)
        for masks in selected:
            for cls, mask in zip((False,True), masks):
                eligible=(gt>=.5)==cls
                expected=torch.ceil(eligible.flatten(1).sum(1)*CLASS_FRACTION).long().clamp(max=2)
                assert torch.equal(mask.flatten(1).sum(1),expected)
                assert not (mask & ~eligible).any()
            assert not (masks[0]&masks[1]).any()
    # Construct one common error and one large view-specific error.
    g=torch.zeros(1,1,10,10)
    a=torch.full_like(g,-5.); b=a.clone(); c=a.clone()
    for v in (a,b,c):
        v.flatten()[0]=2
    a.flatten()[1]=20
    b.flatten()[1]=-10
    c.flatten()[1]=-10
    hard=choose_masks([a,b,c],g,'hard')
    pers=choose_masks([a,b,c],g,'persistent')
    assert hard[0][0].flatten()[1] and not pers[0][0].flatten()[1]
    assert pers[0][0].flatten()[0]
    assert all(torch.equal(pers[0][0],m[0]) for m in pers)
    zz=torch.randn_like(gt,requires_grad=True)
    masks=choose_masks([zz,zz,zz],gt,'hard')[0]
    loss=recovery_loss(zz,gt,masks)
    loss.backward()
    assert torch.isfinite(zz.grad).all()
    assert (zz.grad[~(masks[0]|masks[1])]==0).all()
    print('ERF budget, shared-error selection, empty-class and gradient tests PASS')


if __name__=='__main__':
    self_test()

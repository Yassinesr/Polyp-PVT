"""CPU verification of the actual training-path ELOC functions."""
import copy
from types import SimpleNamespace

import torch
from torch import nn
import Train_noaug as train
from hosts import get_host

torch.set_num_threads(2)
torch.manual_seed(17)


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1),
                                 nn.BatchNorm2d(8), nn.Dropout2d(.2))

    def forward(self, x):
        return self.net(x).split(1, dim=1)


def close(a, b):
    torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6)


def main():
    t = torch.arange(25).reshape(1, 1, 5, 5)
    views = [train._eloc_transform(t, i) for i in range(8)]
    assert len({tuple(v.flatten().tolist()) for v in views}) == 8
    for code in range(8):
        inverse = (-code) % 4 if code < 4 else code
        assert torch.equal(train._eloc_transform(views[code], inverse), t)
    assert torch.equal(views[4], t.flip(-1))
    assert torch.equal(views[6], t.flip(-2))
    assert train.ELOC_ARMS['A3'][0] == train.ELOC_ARMS['A5'][0]
    train.HOST = get_host('pranetv2')
    x = torch.randn(4, 3, 12, 12)
    y = torch.rand(4, 1, 12, 12)
    heads = tuple(torch.randn_like(y, requires_grad=True) for _ in range(8))
    from lib.per_image_loss import structure_loss_fgbg_per_image
    scalar = train.HOST.sup_loss(heads, y)
    vector = sum(structure_loss_fgbg_per_image(heads[k], heads[k+4], y, 1-y)
                 for k in (3, 2, 1, 0))
    close(scalar, vector.mean())
    for a, b in zip(torch.autograd.grad(scalar, heads, retain_graph=True),
                    torch.autograd.grad(vector.mean(), heads)):
        close(a, b)
    for arm, (codes, aggregation) in train.ELOC_ARMS.items():
        model = Toy().train()
        replay = copy.deepcopy(model)
        rng = train._rng_snapshot()
        losses = torch.stack([train._eloc_vector(model, x, y, c) for c in codes], dim=1)
        if aggregation == 'max':
            expected = losses.max(dim=1).values.mean()
        else:
            expected = losses.mean()
        expected.backward()
        rng_end = torch.get_rng_state()
        train._rng_restore(rng)
        state = {}
        actual = train._eloc_step(replay, x, y, SimpleNamespace(eloc_arm=arm, amp=False),
                                  state, lambda loss: loss.backward())
        close(actual, expected.detach())
        for a, b in zip(model.parameters(), replay.parameters()):
            close(a.grad, b.grad)
        for a, b in zip(model.buffers(), replay.buffers()):
            close(a, b)
        assert torch.equal(torch.get_rng_state(), rng_end)
        if aggregation == 'max':
            assert state['eloc_counts'] == torch.bincount(
                losses.argmax(dim=1), minlength=len(codes)).tolist()
        print(arm, 'PASS: loss, gradients, BN buffers, RNG and selection')
    print('ELOC CPU verification PASS')


if __name__ == '__main__':
    main()

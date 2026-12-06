"""Check the flips-only control step (--flip_control 1) on CPU, against an independent computation.
Usage: python test_flip_control.py [REPO]   (CPU only, a few seconds)"""
import argparse, os, sys, warnings
import torch, torch.nn as nn
warnings.filterwarnings('ignore')
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__)))
import Train_noaug as T

ok = True


def check(name, cond, info=''):
    global ok
    ok = ok and bool(cond)
    print('{}  {}  {}'.format('PASS' if cond else 'FAIL', name, info))


torch.manual_seed(0)


class Toy(nn.Module):                 # two heads, like Polyp-PVT's P1 and P2
    def __init__(self):
        super().__init__()
        self.a = nn.Conv2d(3, 8, 3, padding=1); self.b = nn.Conv2d(8, 1, 3, padding=1); self.c = nn.Conv2d(8, 1, 5, padding=2)

    def forward(self, x):
        h = torch.tanh(self.a(x)); return self.b(h), self.c(h)


B, H, W = 4, 32, 32
yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')


def batch(n, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 3, H, W, generator=g)
    cy = torch.randint(6, 26, (n,), generator=g); cx = torch.randint(6, 26, (n,), generator=g)
    y = torch.stack([(((yy - cy[i]) ** 2 + (xx - 2 * cx[i] // 3) ** 2) < 30).float() for i in range(n)]).unsqueeze(1)
    return x, y


opt = argparse.Namespace(batchsize=B, amp=0)

# 1. _flip_each orients each sample as asked.
x, y = batch(3, 1)
o = torch.tensor([0, 1, 2])
f = T._flip_each(x, o)
check('_flip_each: 0 upright, 1 left-right, 2 upside-down',
      torch.equal(f[0], x[0]) and torch.equal(f[1], x[1].flip(-1)) and torch.equal(f[2], x[2].flip(-2)))


def step_grads(model, x, y, gen_seed):
    model.zero_grad()
    state = {'flip_gen': torch.Generator().manual_seed(gen_seed)}
    loss = T._flip_control_step(model, x, y, [], opt, state, lambda t, retain=False: t.backward(retain_graph=retain))
    return [p.grad.clone() for p in model.parameters()], float(loss), state


def reference_grads(model, x, y, gen_seed):
    """Written out directly: passes of B images, each oriented from the same draws, weight n/(3B)."""
    model.zero_grad()
    g = torch.Generator().manual_seed(gen_seed)
    total, L = 0.0, 0.0
    for s in range(0, x.shape[0], B):
        xs, ys = x[s:s + B], y[s:s + B]
        o = torch.randint(0, 3, (xs.shape[0],), generator=g)
        xo = torch.stack([xs[i] if o[i] == 0 else xs[i].flip(-1) if o[i] == 1 else xs[i].flip(-2) for i in range(len(o))])
        yo = torch.stack([ys[i] if o[i] == 0 else ys[i].flip(-1) if o[i] == 1 else ys[i].flip(-2) for i in range(len(o))])
        l = T.HOST.sup_loss(T.HOST.heads(model(xo)), yo)
        L = L + (xs.shape[0] / (3.0 * B)) * l
        total += float(l) * xs.shape[0] / (3.0 * B)
    L.backward()
    return [p.grad.clone() for p in model.parameters()], total


def rel(g1, g2):
    num = sum(float((a - b).norm() ** 2) for a, b in zip(g1, g2)) ** 0.5
    den = sum(float(a.norm() ** 2) for a in g2) ** 0.5
    return num / den


# 2. A full batch (3B images): three passes, weight 1/3 each, gradients match the reference.
model = Toy()
x, y = batch(3 * B, 2)
g1, l1, st = step_grads(model, x, y, 7)
g2, l2 = reference_grads(model, x, y, 7)
check('full batch: gradients match the direct computation', rel(g1, g2) < 1e-5, 'rel %.1e' % rel(g1, g2))
check('full batch: logged loss is the mean over the passes', abs(l1 - l2) < 1e-5, '%.5f vs %.5f' % (l1, l2))
check('full batch: three passes of {} images'.format(B), sum(st['flip_counts']) == 3 * B, str(st['flip_counts']))

# 3. A short last batch (2B images): two passes, still weight 1/3 each.
x, y = batch(2 * B, 3)
g1, _, st = step_grads(model, x, y, 11)
g2, _ = reference_grads(model, x, y, 11)
check('short batch: gradients match the direct computation', rel(g1, g2) < 1e-5, 'rel %.1e' % rel(g1, g2))

# 4. The global RNG is untouched (data order and depth masks stay as without the control).
x, y = batch(3 * B, 4)
s0 = torch.get_rng_state()
step_grads(model, x, y, 5)
check('global RNG untouched', torch.equal(s0, torch.get_rng_state()))

# 5. Orientations are uniform over upright / left-right / upside-down.
gen = torch.Generator().manual_seed(123)
draws = torch.randint(0, 3, (60000,), generator=gen)
share = [float((draws == k).float().mean()) for k in range(3)]
check('orientations uniform', all(abs(s - 1 / 3) < 0.01 for s in share), ' '.join('%.3f' % s for s in share))

# 6. With every orientation upright, the control is plain supervised training on the batch.
model.zero_grad()
xb, yb = batch(3 * B, 6)
state = {'flip_gen': torch.Generator().manual_seed(0)}
orig = torch.randint


def zeros_randint(low, high, size, generator=None, **kw):
    return torch.zeros(size, dtype=torch.long)


torch.randint = zeros_randint
try:
    T._flip_control_step(model, xb, yb, [], opt, state, lambda t, retain=False: t.backward(retain_graph=retain))
finally:
    torch.randint = orig
g_ctrl = [p.grad.clone() for p in model.parameters()]
model.zero_grad()
L = sum(T.HOST.sup_loss(T.HOST.heads(model(xb[s:s + B])), yb[s:s + B]) for s in range(0, 3 * B, B)) / 3.0
L.backward()
g_plain = [p.grad.clone() for p in model.parameters()]
check('all upright: equals the mean supervised loss of the three passes', rel(g_ctrl, g_plain) < 1e-5,
      'rel %.1e' % rel(g_ctrl, g_plain))

# 7. Eight orientations: each code is the exact symmetry it names, all eight differ, and the
#    flips coincide with the three-orientation codes (4 = left-right, 6 = upside-down).
x1, _ = batch(1, 9)
ref = {0: x1, 1: torch.rot90(x1, 1, (-2, -1)), 2: torch.rot90(x1, 2, (-2, -1)), 3: torch.rot90(x1, 3, (-2, -1)),
       4: x1.flip(-1), 5: torch.rot90(x1.flip(-1), 1, (-2, -1)), 6: torch.rot90(x1.flip(-1), 2, (-2, -1)),
       7: torch.rot90(x1.flip(-1), 3, (-2, -1))}
outs = {c: T._orient8_each(x1, torch.tensor([c])) for c in range(8)}
check('_orient8_each: every code is its symmetry', all(torch.equal(outs[c], ref[c]) for c in range(8)))
check('_orient8_each: the eight orientations all differ',
      all(not torch.equal(outs[a], outs[b]) for a in range(8) for b in range(a + 1, 8)))
check('_orient8_each: 4 is left-right and 6 upside-down, as codes 1 and 2 of _flip_each',
      torch.equal(outs[4], T._flip_each(x1, torch.tensor([1]))) and torch.equal(outs[6], T._flip_each(x1, torch.tensor([2]))))
xm = torch.stack([x1[0]] * 8)
check('_orient8_each: a mixed batch orients each sample by its own code',
      torch.equal(T._orient8_each(xm, torch.arange(8)), torch.cat([ref[c] for c in range(8)])))

# 8. Standard cost (--flip_passes 1) with eight orientations: gradients match a direct computation.
opt1 = argparse.Namespace(batchsize=B, amp=0, flip_passes=1, orientations=8)


def ref8_grads(model, x, y, gen_seed):
    model.zero_grad()
    g = torch.Generator().manual_seed(gen_seed)
    o = torch.randint(0, 8, (x.shape[0],), generator=g)
    xo = torch.cat([T._orient8_each(x[i:i + 1], o[i:i + 1]) for i in range(len(o))])
    yo = torch.cat([T._orient8_each(y[i:i + 1], o[i:i + 1]) for i in range(len(o))])
    l = T.HOST.sup_loss(T.HOST.heads(model(xo)), yo)
    l.backward()
    return [p.grad.clone() for p in model.parameters()], float(l)


model.zero_grad()
x, y = batch(B, 12)
st1 = {'flip_gen': torch.Generator().manual_seed(21)}
s0 = torch.get_rng_state()
l_step = float(T._flip_control_step(model, x, y, [], opt1, st1, lambda t, retain=False: t.backward(retain_graph=retain)))
g_step = [p.grad.clone() for p in model.parameters()]
g_ref, l_ref = ref8_grads(model, x, y, 21)
check('one pass, eight orientations: gradients match the direct computation', rel(g_step, g_ref) < 1e-5,
      'rel %.1e' % rel(g_step, g_ref))
check('one pass: weight 1, logged loss equals the batch loss', abs(l_step - l_ref) < 1e-5, '%.5f vs %.5f' % (l_step, l_ref))
check('one pass: {} images, eight counters'.format(B), len(st1['flip_counts']) == 8 and sum(st1['flip_counts']) == B,
      str(st1['flip_counts']))
check('eight orientations: global RNG untouched', torch.equal(s0, torch.get_rng_state()))
draws8 = torch.randint(0, 8, (80000,), generator=torch.Generator().manual_seed(5))
share8 = [float((draws8 == k).float().mean()) for k in range(8)]
check('eight orientations uniform', all(abs(s - 1 / 8) < 0.006 for s in share8), ' '.join('%.3f' % s for s in share8))

print('TEST_FLIP_CONTROL', 'PASSED' if ok else 'FAILED')
sys.exit(0 if ok else 1)

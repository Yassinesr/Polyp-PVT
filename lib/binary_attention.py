"""Explicit binary FG/BG attention experiment for pinned PraNet-V2.

Forward adapted from ai4colonoscopy/PraNet-V2 binary_seg/lib/pranet.py
(commit ca08522ae77cbda6c5056609e7951b502dbb08f2). No new parameters.
Legacy reproduces original 1-channel softmax. Spatial uses binary two-class
softmax probability (sigmoid(fg-bg)); global controls for mean gate gain.
"""
from types import MethodType
import torch
import torch.nn.functional as F

MODES=('legacy','global','spatial')
PIN='ca08522ae77cbda6c5056609e7951b502dbb08f2'


def gate(fg,bg,mode):
    if fg.shape!=bg.shape or fg.shape[1]!=1:
        raise ValueError('Expected matching binary heads')
    if mode=='legacy':
        return F.softmax(fg-bg,dim=1)
    a=(fg.float()-bg.float()).sigmoid().to(fg.dtype)
    if mode=='global':
        a=a.mean(dim=(-2,-1),keepdim=True)
    elif mode!='spatial':
        raise ValueError(mode)
    return a


def refine(current,fg,bg,mode):
    return current+current*gate(fg,bg,mode)


def binary_forward(self,x,segSize=None):
    mode=self.binary_attention_mode
    b=self.backbone
    x=b.maxpool(b.relu(b.bn1(b.conv1(x))))
    x1=b.layer1(x); x2=b.layer2(x1); x3=b.layer3(x2); x4=b.layer4(x3)
    r2=self.rfb2_1(x2); r3=self.rfb3_1(x3); r4=self.rfb4_1(x4)
    f5,b5=self.agg1(r4,r3,r2)
    # Preserve upstream interpolation and every parameterized operation.
    def up(t,scale):
        return F.interpolate(t,scale_factor=scale,mode='bilinear')
    def output(t,stride):
        return up(t,stride/self.sem_downsample)
    x=self.ra4_conv1(x4)
    x=F.relu(self.ra4_conv2(x))
    x=F.relu(self.ra4_conv3(x))
    x=F.relu(self.ra4_conv4(x))
    f4=self.ra4_conv5_fg(x); b4=self.ra4_conv5_bg(x)
    f4=refine(f4,up(f5,.25),up(b5,.25),mode)
    x=self.ra3_conv1(x3)
    x=F.relu(self.ra3_conv2(x))
    x=F.relu(self.ra3_conv3(x))
    f3=self.ra3_conv4_fg(x); b3=self.ra3_conv4_bg(x)
    f3=refine(f3,up(f4,2),up(b4,2),mode)
    x=self.ra2_conv1(x2)
    x=F.relu(self.ra2_conv2(x))
    x=F.relu(self.ra2_conv3(x))
    f2=self.ra2_conv4_fg(x); b2=self.ra2_conv4_bg(x)
    f2=refine(f2,up(f3,2),up(b3,2),mode)
    return (output(f2,8),output(f3,16),output(f4,32),output(f5,8),
            output(b2,8),output(b3,16),output(b4,32),output(b5,8))


def install(model,mode,verify=False):
    if mode not in MODES or model.num_class!=1 or not model.use_softmax:
        raise ValueError('Unsupported binary host or mode')
    if mode=='legacy':
        return model
    if verify:
        # Real-model equivalence check before changing the gate.
        training=model.training
        model.eval()
        model.binary_attention_mode='legacy'
        with torch.no_grad():
            x=torch.zeros(1,3,352,352,device=next(model.parameters()).device)
            expected=model(x)
            actual=binary_forward(model,x)
            for a,b in zip(actual,expected):
                torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6)
        model.train(training)
        print('Binary attention legacy-forward equivalence PASS',flush=True)
    model.binary_attention_mode=mode
    model.forward=MethodType(binary_forward,model)
    print('Binary attention mode:',mode,flush=True)
    return model


def recorded_mode(run):
    path=run/'attention_mode.txt'
    mode=path.read_text().strip() if path.is_file() else 'legacy'
    if mode not in MODES:
        raise ValueError('Invalid recorded attention mode')
    # Cross-check manifest against command, so a missing metadata file cannot
    # silently reinterpret a new checkpoint using the legacy forward.
    cmd=run/'command.txt'
    if cmd.is_file():
        import shlex
        args=shlex.split(cmd.read_text())
        expected=args[args.index('--binary_attention')+1] if '--binary_attention' in args else 'legacy'
        if expected!=mode:
            raise ValueError('Attention mode differs from training command')
    return mode


@torch.no_grad()
def dependency_check(model,x):
    """Force each source FG/BG margin to opposite signs; observe next head."""
    if model.training:
        raise ValueError('Dependency check requires eval mode')
    stages=[('p5_to_p4','agg1',None,2),
            ('p4_to_p3','ra4_conv5_fg','ra4_conv5_bg',1),
            ('p3_to_p2','ra3_conv4_fg','ra3_conv4_bg',0)]
    result={}
    for key,fg,bg,dst in stages:
        outputs=[]
        for sign in (-1,1):
            handles=[]
            if bg is None:
                handles.append(model.get_submodule(fg).register_forward_hook(
                    lambda _,__,v:(torch.full_like(v[0],8*sign),torch.full_like(v[1],-8*sign))))
            else:
                handles.append(model.get_submodule(fg).register_forward_hook(
                    lambda _,__,v:torch.full_like(v,8*sign)))
                handles.append(model.get_submodule(bg).register_forward_hook(
                    lambda _,__,v:torch.full_like(v,-8*sign)))
            try:
                outputs.append(model(x)[dst].detach().clone())
            finally:
                for h in handles:
                    h.remove()
        result[key]=float((outputs[0]-outputs[1]).abs().max())
    return result


def self_test():
    fg=torch.tensor([[[[-2.,0.,2.]]]],requires_grad=True)
    bg=torch.zeros_like(fg)
    legacy=gate(fg,bg,'legacy')
    spatial=gate(fg,bg,'spatial')
    glob=gate(fg,bg,'global')
    assert torch.equal(legacy,torch.ones_like(fg))
    two_class=torch.cat([fg,bg],1).softmax(1)[:,:1]
    torch.testing.assert_close(spatial,two_class)
    torch.testing.assert_close(glob,spatial.mean((-2,-1),keepdim=True))
    assert spatial.std()>0 and glob.numel()==1
    grad=torch.autograd.grad(spatial.sum(),fg)[0]
    assert (grad>0).all()
    assert (torch.autograd.grad(legacy.sum(),fg)[0]==0).all()
    print('Binary softmax equivalence, spatial variation and gradient tests PASS')


if __name__=='__main__':
    self_test()

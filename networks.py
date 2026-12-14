"""Nominal F1 dynamics and policy. State = position, R_WP, world v,w, q,dq."""
import torch
from torch import nn
from physics import ET, URDF, origin, vec, names, np, cfg
cat=lambda *x:torch.cat(x,-1)
def mul(R,x):return (R@x.unsqueeze(-1)).squeeze(-1)
def transpose(R):return R.transpose(-1,-2)
def split(s):
    p,R,v,w,q,dq=s.split([3,9,3,3,29,29],-1)
    return p,R.unflatten(-1,(3,3)),v,w,q,dq

def rotation(x):
    a,b,c=x.unbind(-1)
    z=a*0
    K=torch.stack([z,-c,b,c,z,-a,-b,a,z],-1).unflatten(-1,(3,3))
    t=x.norm(dim=-1)[...,None,None]/torch.pi
    return torch.eye(3,device=x.device)+torch.sinc(t)*K+.5*torch.sinc(t/2).square()*(K@K)

def rep(s):
    p,R,v,w,q,dq=split(s)
    return cat(p[...,2:],-R[...,2,:],mul(transpose(R),v),mul(transpose(R),w),q,dq)

def heading(R,v):
    f=nn.functional.normalize(R[...,:2,0],dim=-1,eps=1e-6)
    return torch.stack([(v[...,:2]*f).sum(-1),v[...,1]*f[...,0]-v[...,0]*f[...,1],v[...,2]],-1)

def goal(s,ref,critic=False):
    p,R,*_=split(s)
    x,U,v,w,q,dq=split(ref)
    rel=transpose(R).unsqueeze(-3)@U
    col=rel[...,:,:2].flatten(-2)
    if critic:col=cat(col,mul(transpose(R).unsqueeze(-3),x-p.unsqueeze(-2)))
    return cat(q,dq*.1,col).flatten(-2)

def mlp(n,dims,out):
    layers=[]
    for d in dims:
        layers.extend([nn.Linear(n,d),nn.LayerNorm(d),nn.GELU()])
        n=d
    return nn.Sequential(*layers,nn.Linear(n,out))

class Sensors(nn.Module):
    def __init__(self,q0):
        super().__init__()
        self.register_buffer('q0',q0)
        u=ET.parse(URDF)
        B=[]; axes=[]
        for ax in ('yaw','roll','pitch'):
            j=u.find("./joint[@name='lumbar_"+ax+"_joint']")
            B.append(origin(j.find('origin'))[1])
            axes.append(vec(j.find('axis').get('xyz')))
        self.register_buffer('fixed',torch.tensor(np.stack(B),dtype=torch.float))
        self.register_buffer('axes',torch.tensor(np.stack(axes),dtype=torch.float))
        self.register_buffer('Z',self.fixed[0]@self.fixed[1]@self.fixed[2])
    def torso(self,s):
        _,R,_,w,q,dq=split(s)
        for i in range(3):
            R=R@self.fixed[i]
            w=w+(R@self.axes[i])*dq[...,12+i:13+i]
            R=R@rotation(q[...,12+i:13+i]*self.axes[i])
        S=R@self.Z.T
        return S,w
    def forward(self,s,last):
        R,w=self.torso(s)
        q,dq=split(s)[-2:]
        return cat(-R[...,2,:],mul(transpose(R),w),q-self.q0,dq,last)

class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        sizes=cfg['networks_proposal']
        self.motion=mlp(384,sizes['motion'],32)
        self.velocity=mlp(839,sizes['velocity'],32)
        self.decoder=mlp(497,sizes['decoder'],29)
        self.register_buffer('idx',torch.tensor([25+i for i in cfg['timing']['velocity_offsets']]))
        self.register_buffer('scale',torch.tensor([1.]*3+[.25]*3+[1.]*29+[.1]*29+[1.]*29))
        self.register_buffer('cmd_scale',torch.tensor([.4,.8]))
    def encode(self,h,c,mt):
        if mt:return self.motion(c).tanh()
        x=(h.index_select(1,self.idx)*self.scale).flatten(1)
        return self.velocity(cat(x,c/self.cmd_scale)).tanh()
    def forward(self,h,c,mt=False):
        z=self.encode(h,c,mt)
        return self.decoder(cat(z,(h[:,-5:]*self.scale).flatten(1))).tanh()

class World(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=mlp(97,cfg['networks_proposal']['wm'],35)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer('scale',torch.ones(35))
    def forward(self,s,target):
        p,R,v,w,q,dq=split(s)
        dv,dw,dj=(self.net(cat(rep(s),target))*self.scale).split([3,3,29],-1)
        dw=mul(R,dw)
        dv=mul(R,dv)
        N=rotation((w+.5*dw)/cfg['fps'])@R
        return cat(p+(v+.5*dv)/cfg['fps'],N.flatten(-2),v+dv,w+dw,q+(dq+.5*dj)/cfg['fps'],dq+dj)

def push(h,o):return torch.cat([h[:,1:],o[:,None]],1)

def value_input(s,h,c,d,mt):
    return cat(rep(s),h[:,-1,-29:],goal(s,c,True)) if mt else cat(rep(s),h[:,-1,-29:],c,d)

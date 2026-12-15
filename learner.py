from runtime import *
from collections import deque
import copy

def update(loss,opt):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    params=opt.param_groups[0]['params']
    norm=nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
    opt.step()
    return float(norm)

def history(ep,i):
    return ep['o'][torch.arange(i-25,i+1).clamp_min(0)]

def mean2(x):return x.square().mean(-1)

class Learner:
    def __init__(self,plant,mt):
        self.env=plant
        self.dev=plant.dev
        self.opt=plant.opt
        self.mt=mt
        self.actor=Actor().to(self.dev)
        self.actor.velocity.requires_grad_(not mt)
        self.actor.motion.requires_grad_(mt)
        self.actor.decoder.requires_grad_(mt)
        if not mt:
            self.actor.decoder.eval()
            self.actor.motion.eval()
        self.wm=World().to(self.dev)
        self.critic=mlp(499 if mt else 103,cfg['networks_proposal']['critic'],1).to(self.dev)
        self.target_critic=copy.deepcopy(self.critic)
        for p in self.target_critic.parameters():p.requires_grad_(False)
        self.mods=[self.actor,self.wm,self.critic]
        self.opts=[torch.optim.Adam([p for p in m.parameters() if p.requires_grad],lr=self.opt['lr']) for m in self.mods]
        self.buffer=deque(maxlen=self.opt['replay_episodes'])
        self.teacher=[]
        self.pairs=[]
        self.bs=self.opt['batch']
    def stack(self,x):return torch.stack(list(x)).to(self.dev)
    def save(self,path,iteration):
        tmp=path.with_suffix('.tmp')
        torch.save(dict(stage='A' if self.mt else 'B',iteration=iteration,
                   models=[m.state_dict() for m in self.mods],optimizers=[o.state_dict() for o in self.opts],
                   physics_profile=profile,settings=self.opt,names=names,urdf=sha(URDF),q0=self.env.q0),tmp)
        tmp.replace(path)
    def load(self,path,resume=False):
        ck=torch.load(path,map_location=self.dev,weights_only=True)
        if ck.get('physics_profile')!=profile:
            raise ValueError('Checkpoint uses different leg dynamics. Use its original code for replay or restart Stage A.')
        assert ck['names']==names and ck['urdf']==sha(URDF)
        if resume:
            assert ck['stage']==('A' if self.mt else 'B') and ck['settings']==self.opt
            for o,d in zip(self.opts,ck.get('optimizers',[])):o.load_state_dict(d)
        else:assert ck['stage']=='A' and not self.mt
        for m,d in zip(self.mods if resume else self.mods[:2],ck['models']):m.load_state_dict(d)
        self.target_critic.load_state_dict(self.critic.state_dict())
        return ck['iteration'] if resume else 0
    def collect_teacher(self):
        for clip in self.env.clips:
            ep=self.env.collect(self.actor,True,clip=clip,teacher=True)
            self.teacher.append(ep)
            self.pairs.extend((ep,i,c,w) for i,c,w in ep['pairs'])
        if not self.pairs and self.opt['alignment']:raise RuntimeError('No valid closed-loop teacher pairs')
    def fit(self):
        K=self.opt['wm_steps']
        pool=[e for e in self.buffer if e['steps']>=K]
        teachers=[e for e in self.teacher if e['steps']>=K]
        if not pool:return None
        last=None;acc=dict(wm_p=0.,wm_R=0.,wm_q=0.,wm_v=0.,wm_w=0.,wm_dq=0.)
        for _ in range(int(self.opt.get('wm_updates',1))):
            windows=[]
            for i in range(self.bs):
                e=random.choice(teachers if teachers and i%2 else pool)
                j=random.randint(0,e['steps']-K)
                windows.append((e['s'][j:j+K+1],e['o'][j+1:j+K+1,-29:]))
            x,a=map(self.stack,zip(*windows))
            t=self.env.process(a.flatten(0,1))[1].view_as(a)
            self.wm.requires_grad_(True)
            s=x[:,0]
            loss=0
            for j in range(K):
                s=self.wm(s,t[:,j])
                p,R,v,w,q,dq=split(s-x[:,j+1])
                ep=mean2(p)*100;eR=mean2(R.flatten(1))*10;eq=mean2(q)*100
                loss=loss+(ep+eR+eq+mean2(v)+mean2(w)+mean2(dq)*.1).mean()/K
                for k,e_ in (('wm_p',ep),('wm_R',eR),('wm_q',eq),('wm_v',mean2(v)),('wm_w',mean2(w)),('wm_dq',mean2(dq)*.1)):
                    acc[k]+=float(e_.mean())/(K*int(self.opt.get('wm_updates',1)))
            update(loss,self.opts[1])
            self.wm.requires_grad_(False)
            last=loss.item()
            self.wm_terms=acc
        return last
    def safety(self,s,raw):
        q,dq=split(s)[-2:]
        lo,hi,speed=self.env.limits
        penalty=mean2((dq.abs()/speed-1).relu())
        for x in (q,raw):
            penalty=penalty+mean2((x-hi).relu()+(lo-x).relu())
            for i,side in ((4,'left'),(10,'right')):
                margin=self.env.ws.motor_margin(x[:,i:i+2],side).float()
                penalty=penalty+(self.opt['margin']-margin).relu().square()
        return penalty
    def reward(self,s,a,last,raw,c,d):
        o=self.opt
        p,R,v,w,q,dq=split(s)
        S,_=self.env.sensor.torso(s)
        risk=torch.minimum(p[:,2]-o['fall_height'],S[:,2,2]-o['upright_cos'])
        done=torch.sigmoid(-risk/o['termination_width'])
        if self.mt:
            dp,dR,dv,dw,dq0,ddq=split(s-c[:,0])
            r=sum(torch.exp(-mean2(e/scale)) for e,scale in [
                (dp,o['position_scale']),(dR.flatten(1),o['rotation_scale']),
                (dq0,o['joint_scale']),(ddq,o['joint_velocity_scale']),
                (dv,o['velocity_scale']),(dw,o['velocity_scale'])])
        else:
            e=error(s,c)
            d=d.lerp(e,float(cfg['reward']['ema']['alpha']))
            u=d[:,[0,2]]/d.new_tensor(o['residual_scale'])
            instant=e[:,[0,2]]/e.new_tensor(o['command_width'])
            r=torch.exp(-instant.square()).sum(-1)
            r=r-o['residual_weight']*((u.square()+o['epsilon']**2).sqrt()-o['epsilon']).sum(-1)
            r=r-o['drift']*d[:,1].square()
            vs,ws=o['settle_speed']
            gate=torch.exp(-v[:,:2].square().sum(-1)/vs**2-w[:,2].square()/ws**2).detach()
            zero=c[:,2]*(c[:,:2]==0).all(-1)
            r=r-zero*(mean2(v)+mean2(w)+o['still']*gate*mean2(dq[:,:12]))
        r=r-o['bounds']*self.safety(s,raw)-o['smooth']*mean2(a-last)
        return (1-done)*r-done*o['failure'],done,d
    def align(self):
        sample=random.choices(self.pairs,weights=[p[3] for p in self.pairs],k=self.bs)
        h=self.stack(history(e,i) for e,i,c,w in sample)
        c=torch.tensor([c for e,i,c,w in sample],device=self.dev)
        with torch.no_grad():
            s=self.stack(e['s'][i] for e,i,c,w in sample)
            g=self.stack(e['ref'][i:i+26:5] for e,i,c,w in sample)
            target=self.actor.encode(h,goal(s,g),True)
        return mean2(self.actor.encode(h,c,False)-target).mean()
    def policy(self):
        H=self.opt['horizon']
        gamma=self.opt['gamma']
        episodes=[e for e in self.buffer if len(e['ref'] if self.mt else e['c'])>=H+1+(25 if self.mt else 0)]
        starts=[]
        for ep in random.choices(episodes,k=self.bs):
            plan=ep['ref'] if self.mt else ep['c']
            width=H+1+(25 if self.mt else 0)
            i=random.randint(0,min(ep['steps']-1,len(plan)-width))
            starts.append((ep['s'][i],history(ep,i),ep['d'][i],plan[i:i+width]))
        s,h,d,plan=map(self.stack,zip(*starts))
        self.critic.requires_grad_(False)
        values=[];obs=[];rewards=[];discounts=[]
        for j in range(H+1):
            c=plan[:,j:j+26:5] if self.mt else plan[:,j]
            x=value_input(s,h,c,d,self.mt)
            obs.append(x.detach())
            values.append(self.target_critic(x).squeeze(-1))
            if j==H:break
            a=self.actor(h,goal(s,c) if self.mt else c[:,:2],self.mt)
            raw,t=self.env.process(a)
            s=self.wm(s,t)
            # Align the reward with the frame the WM has just advanced to (was off by one).
            c_next=plan[:,j+1:j+27:5] if self.mt else c
            r,done,d=self.reward(s,a,h[:,-1,-29:],raw,c_next,d)
            h=push(h,self.env.sensor(s,a))
            rewards.append(r)
            discounts.append(gamma*(1-done))
        ret=values[-1]
        targets=[]
        lam=self.opt['gae_lambda']
        y=ret.detach()
        for j in reversed(range(H)):
            ret=rewards[j]+discounts[j]*ret
            y=rewards[j].detach()+discounts[j].detach()*((1-lam)*values[j+1].detach()+lam*y)
            targets.append(y)
        aux=self.align() if not self.mt and self.opt['alignment'] else ret.new_zeros(())
        loss=-ret.mean()+self.opt['alignment']*aux
        norm=update(loss,self.opts[0])
        self.critic.requires_grad_(True)
        vloss=None
        for _ in range(int(self.opt.get('critic_updates',1))):
            vloss=(self.critic(torch.cat(obs[:-1])).flatten()-torch.cat(targets[::-1])).square().mean()
            update(vloss,self.opts[2])
        with torch.no_grad():
            tau=float(self.opt.get('tau',0.005))
            for pt,p in zip(self.target_critic.parameters(),self.critic.parameters()):
                pt.mul_(1-tau).add_(tau*p)
        return dict(actor=loss.item(),gradient=norm,critic=vloss.item(),alignment=aux.item())

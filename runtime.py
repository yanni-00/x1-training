import random
from actuation import LegDrive
from physics import *
from networks import *

def read(p):
    with (B/p).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def references(part):
    clips=[]
    for r in read('reference_audit/'+part+'.csv'):
        path=ROOT/r['npz']
        if sha(path)!=r['sha256']:raise ValueError(path)
        with np.load(path) as z:
            idx=[z['joint_names'].tolist().index(n) for n in names]
            a,b=int(r['a']),int(r['b'])
            x=np.column_stack([z['root_pos_w'],quatR(z['root_quat_w'].astype(float)).reshape(-1,9),
                z['root_lin_vel_w'],z['root_ang_vel_w'],z['joint_pos'][:,idx],z['joint_vel'][:,idx]])[a:b]
            assert len(x)==b-a and z['fps'].item()==cfg['fps']
            clips.append((r,torch.tensor(x,dtype=torch.float)))
    return clips

def schedule():
    seq=[]
    for r in read('command_audit/schedule.csv'):
        if int(r['segment'])==0:seq.append((r['reset'],[]))
        parts=seq[-1][1]
        c=torch.tensor([float(r['vx']),float(r['wz']),float(r['band']=='Z')])
        n=int(r['ramp_ticks'])
        if n:
            ramp=torch.lerp(parts[-1][-1],c,torch.arange(n)[:,None]/n)
            ramp[:,2]=0
            parts.append(ramp)
        parts.append(c.repeat(int(r['hold_ticks']),1))
    return [(k,torch.cat(s)) for k,s in seq]

def error(s,c):
    _,R,v,w,_,_=split(s)
    vel=heading(R,v)
    return torch.stack([vel[...,0]-c[...,0],vel[...,1],w[...,2]-c[...,1]],-1)

class Plant:
    def __init__(self,path,opt,device,train='train'):
        self.opt=opt
        self.clips=references(train)
        self.stand=next(x for r,x in self.clips if r['group']=='静立')
        self.q0=split(self.stand)[4].mean(0)
        self.sensor=Sensors(self.q0.clone()).to(device)
        self.ws=load_ankle_workspace(device=device)
        self.m,self.i,self.j=model(path)
        self.d=mj.MjData(self.m)
        self.m.opt.timestep=1/(cfg['fps']*opt['substeps'])
        self.kp=np.array([r['kp_trial'] for r in rows])
        self.kd=np.array([r['kd_trial'] for r in rows])
        u=ET.parse(URDF)
        lim=np.array([[float(u.find("./joint[@name='"+n+"']/limit").get(key)) for key in ('lower','upper','velocity','effort')] for n in names])
        self.limits=torch.tensor(lim[:,:3].T,dtype=torch.float,device=device)
        self.max_torque=lim[:,3]
        cpu_ws=self.ws if str(device)=='cpu' else load_ankle_workspace(device='cpu')
        self.drive=LegDrive(profile,names,cpu_ws,self.m.opt.timestep)
        self.dev=device
        self.schedules=schedule()
        self.anchors={(r['id'],int(r['center'])):r for r in read('reference_audit/'+('contrast_' if train.startswith('contrast') else '')+'anchors.csv')}
        self.feet=[self.m.geom(n).id for n in ('left_ankle_roll','right_ankle_roll')]
    def reset(self,x):
        m,d=self.m,self.d
        mj.mj_resetData(m,d)
        self.drive.filtered.fill(0.)
        p,R,v,w,q,dq=split(x)
        d.qpos[:3]=p.numpy()
        mj.mju_mat2Quat(d.qpos[3:7],R.numpy().astype(float).flatten())
        d.qpos[self.i]=q.numpy()
        d.qvel[:3]=v.numpy()
        d.qvel[3:6]=(R.T@w).numpy()
        d.qvel[self.j]=dq.numpy()
        mj.mj_forward(m,d)
    def state(self):
        d=self.d
        R=quatR(d.qpos[None,3:7])[0]
        return torch.tensor(np.r_[d.qpos[:3],R.ravel(),d.qvel[:3],R@d.qvel[3:6],d.qpos[self.i],d.qvel[self.j]],dtype=torch.float)
    def process(self,action):
        raw=self.sensor.q0+self.opt['action_scale']*action
        lo,hi,_=self.limits
        t=raw.clamp(lo,hi)
        if self.opt['limit_ankle']:
            # Exact forward projection. Straight-through only for the projection derivative.
            with torch.no_grad():
                z=t.clone()
                for i,side in [(4,'left'),(10,'right')]:
                    z[:,i:i+2]=self.ws.limit(t[:,i:i+2],side).float()
            t=t+(z-t).detach()
        return raw,t
    def step(self,target):
        d=self.d
        forbidden=False
        for _ in range(self.opt['substeps']):
            tau=self.kp*(target-d.qpos[self.i])-self.kd*d.qvel[self.j]
            d.qfrc_applied[self.j]=self.drive.torque(d.qpos[self.i],d.qvel[self.j],tau,self.max_torque)
            mj.mj_step(self.m,d)
            forbidden |= any(0 in c.geom and max(c.geom) not in self.feet for c in d.contact)
        if any(w.number for w in d.warning) or not np.isfinite(d.qpos).all():raise FloatingPointError('MuJoCo warning or invalid pose')
        return self.state(),forbidden
    @torch.no_grad()
    def collect(self,actor,mt,noise=0.,clip=None,cmd=None,start=0,teacher=False,rsi=False):
        if mt:
            if clip is None:clip=random.choices(self.clips,[float(r['prob']) for r,_ in self.clips])[0]
            r,ref=clip
            # RSI for training only: start anywhere that still leaves a usable window.
            if rsi:start=random.randint(0,max(0,len(ref)-26-32))
            x=ref[start]
            end=len(ref)-26-start
            cmd=torch.zeros(end+1,3)
        else:
            if cmd is None:
                kind,cmd=random.choice(self.schedules)
                if kind=='stand':x=random.choice(self.stand)
                else:
                    _,rsi=random.choice([(r,y) for r,y in self.clips if r['group'].startswith(('直行','走转','近原地'))])
                    x=random.choice(rsi[25:-25])
            else:x=clip[1][start] if clip else self.stand[0]
            end=len(cmd)-1
        self.reset(x)
        s=self.state().to(self.dev)[None]
        h=None
        a=s.new_zeros(1,29)
        d=error(s,cmd[0].to(self.dev))
        rec=[];pairs=[];failed=False;reason=None
        if mt:ref=ref.to(self.dev)
        for i in range(end+1):
            obs=self.sensor(s,a)
            h=obs[:,None].repeat(1,26,1) if h is None else push(h,obs)
            rec.append((s[0],obs[0],d[0]))
            if failed:break
            c=cmd[i:i+1].to(self.dev)
            if mt:
                j=start+i
                goal_now=goal(s,ref[None,j:j+26:5])
                if teacher and i>=25:
                    label=self.anchors.get((r['id'],j+int(r['a'])))
                    if label:
                        e=(s[0,18:47]-ref[j,18:47]).square().mean().sqrt().item()
                        if e<self.opt['tracking_gate']:
                            factors=1+abs(float(label['residual_v']))/.1+abs(float(label['residual_w']))/.25
                            if not r['group'].startswith('直行'):factors+=abs(float(label['observed_vy']))/self.opt['lateral_gate']
                            pairs.append((i,[float(label['label_vx']),float(label['label_wz'])],float(label['weight'])/factors))
            else:goal_now=c[:,:2]
            if i==end:break
            a=actor(h,goal_now,mt)
            if noise:a=(a+noise*torch.randn_like(a)).clamp(-1,1)
            raw,t=self.process(a)
            if not torch.isfinite(t).all():raise FloatingPointError('invalid command')
            x,hit=self.step(t[0].cpu().numpy())
            s=x.to(self.dev)[None]
            d=d.lerp(error(s,c),float(cfg['reward']['ema']['alpha']))
            S,_=self.sensor.torso(s)
            failed=hit or x[2].item()<self.opt['fall_height'] or S[0,2,2].item()<self.opt['upright_cos']
            if failed:
                reason=('forbidden' if hit else
                        ('fall_height' if x[2].item()<self.opt['fall_height'] else 'upright_cos'))
        states,o,ema=[torch.stack(v).cpu() for v in zip(*rec)]
        if failed:pairs=[p for p in pairs if p[0]+1<len(rec)-1]
        return dict(s=states,o=o,d=ema,c=cmd,ref=ref[start:].cpu() if mt else None,
                    pairs=pairs,failed=failed,reason=reason,steps=len(rec)-1)

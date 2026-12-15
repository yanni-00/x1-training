"""F1 nominal simulation reference runner. No jobs are started on import."""
import argparse, tempfile, io
from learner import *

_W={}
def _init_worker(opt,path,part='train'):
    import torch
    from runtime import Plant
    from networks import Actor
    torch.set_num_threads(1)
    o=dict(opt);o['batch']=2
    env=Plant(path,o,'cpu',part)
    a=Actor();a.eval()
    for p in a.parameters():p.requires_grad_(False)
    _W.update(env=env,actor=a)

def _collect_job(job):
    import random as _r
    import torch
    state,seed,mt,noise=job
    _W['actor'].load_state_dict(state)
    _r.seed(seed);torch.manual_seed(seed)
    ep=_W['env'].collect(_W['actor'],mt,noise,rsi=mt)
    return {k:(v.numpy() if hasattr(v,'numpy') else v)
            for k,v in ep.items() if k in ('s','o','d','c','ref','failed','reason','steps')}

def export(actor,out):
    import onnxruntime as ort
    actor=actor.cpu().eval()
    h,c=torch.randn(1,26,93),torch.randn(1,2)
    class Deploy(nn.Module):
        def __init__(self):
            super().__init__()
            self.net=actor
        def forward(self,history,cmd):return self.net(history,cmd)
    stream=io.BytesIO()
    torch.onnx.export(Deploy(),(h,c),stream,opset_version=17,input_names=['history','cmd'],output_names=['raw_action'])
    session=ort.InferenceSession(stream.getvalue(),providers=['CPUExecutionProvider'])
    err=0
    for x,y in ((h,c),(h[:,:1].expand_as(h),torch.zeros_like(c))):
        v=session.run(None,{'history':x.numpy(),'cmd':y.numpy()})[0]
        err=max(err,float(np.abs(v-actor(x,y).detach().numpy()).max()))
    if err>=1e-5:raise ValueError(err)
    if out:out.write_bytes(stream.getvalue())
    print('onnx_max_abs',err)

def check(env):
    # Probe sensors with nonzero waist rates and compare to simulator body velocity.
    ref=env.clips[0][1]
    for i in [0,len(ref)//2,-1]:
        env.reset(ref[i])
        s=env.state().to(env.dev)[None]
        torch.testing.assert_close(s.cpu()[0],ref[i],rtol=1e-5,atol=1e-5)
        obj=env.m.body('lumbar_pitch_link').id
        twist=np.zeros(6)
        mj.mj_objectVelocity(env.m,env.d,mj.mjtObj.mjOBJ_BODY,obj,twist,0)
        S=env.d.xmat[obj].reshape(3,3)@env.sensor.Z.cpu().numpy().T
        sensor=env.sensor(s,s.new_zeros(1,29))[0,:6].cpu().numpy()
        np.testing.assert_allclose(sensor,np.r_[-S[2],S.T@twist[:3]],atol=1e-5)
    for mt in [True,False]:
        learn=Learner(env,mt)
        for o in learn.opts:o.step=lambda:None
        for clip in env.clips:
            ep=env.collect(learn.actor,mt,clip=clip,cmd=None if mt else torch.zeros(32,3))
            if ep['steps']>=env.opt['wm_steps']:break
        learn.buffer.append(ep)
        if not mt:
            # Synthetic fixture only, not a teacher used by training.
            mock={'ref':ref,'s':ref,'o':torch.randn(len(ref),93)}
            learn.pairs=[(mock,25,[.2,0.],1.)]
        before=[v.detach().clone() for v in learn.actor.parameters()]
        wm=learn.fit()
        if wm is None:raise RuntimeError('No valid continuous WM test window')
        metrics=learn.policy()
        assert metrics['gradient']>0 and all(torch.equal(x,y) for x,y in zip(before,learn.actor.parameters()))
        if not mt:
            assert all(p.grad is None for p in learn.actor.decoder.parameters())
            try:export(learn.actor,None)
            except ModuleNotFoundError as e:print('skip onnx check:',e)
        print('dry check',mt,metrics)

def wm_open_loop(l,ep,steps=(1,4,7,8,16)):
    # Stage A->B gate: multi-step open-loop prediction error from the clip start.
    n=min(max(steps),len(ep['s'])-1)
    if n<1:return {}
    a=ep['o'][1:1+n,-29:].to(l.dev)
    t=l.env.process(a)[1]
    out={};s=ep['s'][0].to(l.dev)[None]
    with torch.no_grad():
        for j in range(n):
            s=l.wm(s,t[j:j+1])
            if j+1 not in steps:continue
            p,R,v,w,q,_=split(s);p1,R1,v1,w1,q1,_=split(ep['s'][j+1].to(l.dev)[None])
            rel=R1.transpose(-1,-2)@R
            tr=(rel[...,0,0]+rel[...,1,1]+rel[...,2,2]).clamp(-1,3)
            out['wm_step_%d'%(j+1)]=dict(z=abs(p[0,2].item()-p1[0,2].item()),
                tilt=float(torch.rad2deg(torch.acos(((tr-1)/2).clamp(-1,1)))),
                vx=abs((heading(R,v)[0,0]-heading(R1,v1)[0,0]).item()),
                wz=abs((w[0,2]-w1[0,2]).item()),
                q=float((q-q1).square().mean().sqrt()))
    return out

def evaluate(l,out,part,save_npz=False):
    env=l.env
    cases=references(part)
    out.mkdir(parents=True,exist_ok=True)
    data=[]
    cmds=read('design_audit/validation_commands.csv')
    def record(name,ep,command=None):
        p,R,v,w,q,dq=split(ep['s'])
        vel=heading(R,v)
        margins=[]; valid=[]
        for i,side in ((4,'left'),(10,'right')):
            a=q[:,i:i+2].to(env.dev)
            margins.append(env.ws.motor_margin(a,side).cpu())
            valid.append(env.ws.supports(a,side).cpu())
        row=dict(name=name,steps=ep['steps'],failed=ep['failed'],vx=vel[:,0].mean().item(),
                 wz=w[:,2].mean().item(),min_margin=torch.stack(margins).min().item(),
                 supported=torch.stack(valid).all(0).float().mean().item(),
                 reason=ep.get('reason'))
        row.update(wm_open_loop(l,ep))
        if command is not None:
            diff=error(ep['s'][1:],command[:ep['steps']])
            row['mae_vx_vy_wz']=diff.abs().mean(0).tolist()
        if ep['ref'] is not None:
            row['q_rmse']=float((q-ep['ref'][:len(q),18:47]).square().mean().sqrt())
        if save_npz:np.savez_compressed(out/(name+'.npz'),state=ep['s'].numpy(),obs=ep['o'].numpy(),cmd=ep['c'].numpy())
        data.append(row)
    for clip in cases:
        r,ref=clip
        key=r['id']+'_'+r['a']
        if l.mt:record('M1_'+key,env.collect(l.actor,True,clip=clip))
        if part!='validation':continue
        cc=[x for x in cmds if x['id']==r['id'] and x['a']==r['a']]
        if not cc:continue
        c=torch.tensor([[float(x['cx']),float(x['cw']),0.] for x in cc])
        c=torch.cat([c,c[-1:]])
        group='extra' if any(int(x['outside_upper_or_reverse']) for x in cc) else 'nominal'
        ep=env.collect(l.actor,l.mt,clip=clip,start=25,cmd=c)
        record('M2_'+group+'_'+key,ep,c)
    if not l.mt:
        spec=cfg['evaluation_proposal']['m3']
        n=int(cfg['fps']*spec['stand_s'])
        tests={'stand':torch.zeros(n,3)}
        for v in spec['low_vx']+spec['main_vx']:
            tests['step_'+str(v)]=torch.tensor([[0.,0.,1.],[v,0.,0.],[0.,0.,1.]]).repeat_interleave(n,0)
        low,high,_=spec['ramp_vx']
        ramp=torch.linspace(low,high,n)
        tests['ramp']=torch.stack([torch.cat([ramp,ramp.flip(0)]),torch.zeros(n*2),torch.zeros(n*2)],1)
        for v in [0.]+spec['arc_vx']:
            for z in spec['arc_abs_wz'] if v else spec['pivot_abs_wz']:
                for sign in (-1,1):
                    tests[f'turn_{v}_{sign*z}']=torch.tensor([v,z*sign,0.]).repeat(n,1)
        for name,c in tests.items():
            c[:,2]=(c[:,:2]==0).all(-1)
            c=torch.cat([c,c[-1:]])
            record('M3_'+name,env.collect(l.actor,False,cmd=c),c)
    (out/'metrics.json').write_text(json.dumps(data,indent=2),encoding='utf8')
    print('cases',len(data),'failed',sum(x['failed'] for x in data))
    fails=sorted(x['steps'] for x in data if x['failed'])
    if fails:
        from collections import Counter
        print('fail steps min/p50/max',fails[0],fails[len(fails)//2],fails[-1],
              'reasons',dict(Counter(x['reason'] for x in data if x['failed'])))
    keys=sorted((k for k in (data[0] if data else {}) if k.startswith('wm_step_')),
                key=lambda s:int(s.split('_')[-1]))
    for k in keys:
        rows=[x[k] for x in data if k in x]
        if not rows:continue
        avg={f:sum(r[f] for r in rows)/len(rows) for f in rows[0]}
        print(f'wm {k}: z={avg["z"]:.4f} tilt={avg["tilt"]:.2f} vx={avg["vx"]:.4f} wz={avg["wz"]:.4f} q={avg["q"]:.4f}')
    for x in data:
        if 'W073' in x['name']:
            print('W073',x['name'],'failed',x['failed'],'steps',x['steps'],
                  'supported',round(x['supported'],3),'q_rmse',round(x.get('q_rmse',-1),4),
                  'reason',x.get('reason'))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',nargs='?',choices=['check','A','B','eval','export'])
    parser.add_argument('--mode',dest='mode_flag',choices=['check','A','B','eval','export'])
    parser.add_argument('--out',type=Path)
    parser.add_argument('--settings',type=Path,default=D/'settings.json')
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--contrast',action='store_true')
    parser.add_argument('--iterations',type=int)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--part',choices=['validation','train'],default='validation')
    parser.add_argument('--unlimited-test',action='store_true')
    parser.add_argument('--save-npz',action='store_true')
    parser.add_argument('--eval-every',type=int,default=0)
    a=parser.parse_args()
    a.mode=a.mode or a.mode_flag
    if not a.mode:parser.error('mode required')
    torch.set_num_threads(1)
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    if a.mode!='check' and not a.out:parser.error('--out required')
    if a.mode in ('A','B') and (not a.iterations or a.iterations<1):parser.error('--iterations must be positive')
    if a.mode in ('eval','export','B') or a.resume:
        if not a.checkpoint:parser.error('--checkpoint required')
    opt=json.loads(a.settings.read_text(encoding='utf8'))
    mt=a.mode=='A'
    if a.mode in ('export','eval'):
        ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
        mt=ck['stage']=='A'
        opt=ck['settings']
        if a.mode=='export':
            if mt:parser.error('export needs Stage B')
            actor=Actor()
            actor.load_state_dict(ck['models'][0])
            a.out.mkdir(parents=True,exist_ok=False)
            export(actor,a.out/'velocity.onnx')
            (a.out/'contract.json').write_text(json.dumps(dict(order=ck['names'],offset=ck['q0'].tolist(),
                physics_profile=ck.get('physics_profile'),settings=opt,history=cfg['timing'],imu='torso_zero_base_aligned',urdf=ck['urdf']),indent=2))
            return
    if a.mode=='check':opt['batch']=2
    if a.unlimited_test:
        if a.mode!='eval':parser.error('limiter override only for eval')
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp) if a.mode=='check' else a.out
        if a.mode!='check':out.mkdir(parents=True,exist_ok=False)
        env=Plant(out/'robot.xml',opt,a.device,'contrast_train' if a.contrast else 'train')
        if a.mode=='check':return check(env)
        l=Learner(env,mt)
        if a.mode=='eval':
            l.load(a.checkpoint,True)
            if a.unlimited_test:env.opt['limit_ankle']=False
            return evaluate(l,out,a.part,a.save_npz)
        start=l.load(a.checkpoint,a.resume) if a.checkpoint else 0
        if not mt:l.collect_teacher()
        workers=int(opt.get('workers',1));pool=None
        if workers>1:
            import torch.multiprocessing as mp
            pool=mp.get_context('spawn').Pool(workers,initializer=_init_worker,
                                              initargs=(opt,str(out/'robot.xml'),
                                                        'contrast_train' if a.contrast else 'train'))
        warm=0;win=deque(maxlen=20);best=-1.
        for i in range(start+1,start+a.iterations+1):
            if pool is None:
                eps=[env.collect(l.actor,mt,opt['exploration'],rsi=mt)]
            else:
                state={k:v.detach().cpu() for k,v in l.actor.state_dict().items()}
                res=pool.map(_collect_job,[(state,random.randrange(1<<30),mt,opt['exploration'])
                                           for _ in range(workers)])
                eps=[]
                for rr in res:
                    ep={k:rr[k] for k in rr}
                    for k in ('s','o','d','c','ref'):
                        if ep.get(k) is not None:ep[k]=torch.tensor(ep[k],dtype=torch.float)
                    ep['pairs']=[]
                    eps.append(ep)
            for ep in eps:
                l.buffer.append(ep)
            ep=eps[-1]
            fit=l.fit()
            if fit is None:
                if i==start+a.iterations:raise RuntimeError('No complete WM window')
                continue
            if not warm:
                for _ in range(int(opt.get('wm_warmup',0))):l.fit()
                warm=1
            metrics=None
            for _ in range(int(opt.get('policy_updates',1))):metrics=l.policy()
            line=json.dumps(dict(iteration=i,wm=fit,failed=ep['failed'],length=ep['steps'],**metrics,**getattr(l,'wm_terms',{})))
            print(line,flush=True)
            with (out/'metrics.jsonl').open('a',encoding='utf8') as f:f.write(line+'\n')
            win.append(ep['steps'])
            if i%10==0:
                score=sum(win)/len(win)
                if score>best:
                    best=score;l.save(out/'best.pt',i)
            if i%10==0 or i==start+a.iterations:l.save(out/'latest.pt',i)
            if i==start+a.iterations:l.save(out/f'model_{i}.pt',i)
            if a.eval_every and i%a.eval_every==0 and i<start+a.iterations:
                l.save(out/f'model_{i}.pt',i)
                for part in ('train','validation'):
                    print('=== INLOOP EVAL',i,part,flush=True)
                    rng=(random.getstate(),np.random.get_state(),torch.get_rng_state(),
                         torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
                    evaluate(l,out/f'eval_{i}_{part}',part,a.save_npz)
                    random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2])
                    if rng[3] is not None:torch.cuda.set_rng_state_all(rng[3])
        if pool is not None:pool.close();pool.join()
if __name__=='__main__':main()

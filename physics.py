from pathlib import Path
import hashlib, json, sys, csv, re, xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj

D=Path(__file__).resolve().parent
if (D/'assets').is_dir():
    ROOT=B=D/'assets'
    URDF=B/'robot.urdf'
    from geometry import origin,vec,quatR,sha
else:
    ROOT=D.parents[3]
    B=ROOT/'oma-runs/f1-29dof-supermimic'
    sys.path.insert(0,str(B/'reference_audit'))
    from extract import URDF,ANK,origin,vec,quatR,sha
    sys.path.insert(0,str(ANK))
from humanoid.f1_ankle_limit import load_ankle_workspace
cfg=json.loads((B/'design_audit/design_freeze.json').read_text(encoding='utf8'))
rows=cfg['assets']['by_name']
names=[r['joint'] for r in rows]
profile=json.loads((D/'identified.json').read_text(encoding='utf8'))
for row in rows:
    leg=profile['legs'].get(row['joint'])
    if leg:
        row.update(kp_trial=leg['stiffness'],kd_trial=leg['pd_damping'])
def fmt(a):return ' '.join(map(str,a))
def pose(node):
    p,R=origin(node.find('origin'))
    q=np.empty(4)
    mj.mju_mat2Quat(q,R.flatten())
    return dict(pos=fmt(p),quat=fmt(q))

def convert(path):
    from scipy.spatial import ConvexHull
    assert sha(URDF)==cfg['assets']['urdf']
    u=ET.parse(URDF)
    sub=ET.SubElement
    root=ET.Element('mujoco',model='F1')
    sub(root,'compiler',angle='radian',inertiafromgeom='false',balanceinertia='true')
    sub(root,'option',integrator='implicitfast')
    asset=sub(root,'asset')
    world=sub(root,'worldbody')
    sub(world,'geom',type='plane',size='0 0 0.1',name='floor',contype='2',conaffinity='1')
    def add(parent,n,j=None):
        l=u.find("./link[@name='"+n+"']")
        body=sub(parent,'body',name=n,**(pose(j) if j is not None else {}))
        if j is None:sub(body,'freejoint')
        elif j.get('type')!='fixed':
            lim=j.find('limit')
            sub(body,'joint',name=j.get('name'),axis=j.find('axis').get('xyz'),range=lim.get('lower')+' '+lim.get('upper'))
        i=l.find('inertial')
        if i is not None and float(i.find('mass').get('value'))>0:
            a=i.find('inertia')
            p,R=origin(i.find('origin'))
            J=R@np.array([[float(a.get('i'+''.join(sorted([x,y])))) for y in 'xyz'] for x in 'xyz'])@R.T
            sub(body,'inertial',mass=i.find('mass').get('value'),pos=fmt(p),fullinertia=fmt(J[[0,1,2,0,0,1],[0,1,2,1,2,2]]))
        geom=l.find('collision')
        if geom is None and j is not None and j.get('type')!='fixed':geom=l.find('visual')
        if geom is not None:
            m=geom.find('geometry/mesh')
            src=URDF.parent/m.get('filename')
            v=np.fromstring(b' '.join(re.findall(rb'vertex\s+([^\r\n]+)',src.read_bytes())),sep=' ').reshape(-1,3)*vec(m.get('scale','1 1 1'))
            if not len(v):
                v=np.frombuffer(src.read_bytes(),dtype=[('normal','<3f4'),('v','<9f4'),('attr','<u2')],offset=84)['v'].reshape(-1,3)*vec(m.get('scale','1 1 1'))
            v=v[ConvexHull(v).vertices]
            sub(asset,'mesh',name=n,vertex=fmt(v.ravel()))
            sub(body,'geom',name=n,type='mesh',mesh=n,**pose(geom),contype='1',conaffinity='2')
        for child in u.findall('joint'):
            if child.find('parent').get('link')==n:add(body,child.find('child').get('link'),child)
    add(world,'base_link')
    xml=ET.tostring(root,encoding='unicode')
    mj.MjModel.from_xml_string(xml)
    path.write_text(xml,encoding='utf8')

def model(path):
    if (D/'assets').is_dir():path=B/'robot.xml'
    elif not path.exists():convert(path)
    m=mj.MjModel.from_xml_string(path.read_text(encoding='utf8'))
    assert m.nv==35 and m.nq==36
    ids=np.array([m.joint(n).id for n in names])
    q,v=m.jnt_qposadr[ids],m.jnt_dofadr[ids]
    for idx,r in zip(v,rows):
        leg=profile['legs'].get(r['joint'])
        if leg:
            # LegDrive subtracts the complete passive torque after motor clipping.
            m.dof_damping[idx]=m.dof_frictionloss[idx]=0.
            m.dof_armature[idx]=leg['armature']
            continue
        m.dof_damping[idx]=float(r['urdf_damping'])
        m.dof_frictionloss[idx]=r['candidate_Fc'] or 0
        # Rotor-inertia placeholder: explicit PD with zero armature self-excites
        # (ankle roll |dq| up to 202 rad/s, see TASK_20261214_646); 0.01 removes it.
        m.dof_armature[idx]=0.01
    return m,q,v

if __name__=='__main__':
    print(model(Path(sys.argv[1]))[1:])

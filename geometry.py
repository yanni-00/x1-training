import numpy as np, hashlib
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def vec(s):return np.fromstring(s,sep=' ')
def rot(axis,q):
    x,y,z=axis
    K=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    return np.eye(3)+np.sin(q)[...,None,None]*K+(1-np.cos(q))[...,None,None]*(K@K)
def origin(node):
    a,b,c=vec(node.get('rpy'))
    X,Y,Z=np.eye(3)
    return vec(node.get('xyz')),rot(Z,c)@rot(Y,b)@rot(X,a)
def quatR(q):
    w,x,y,z=(q/np.linalg.norm(q,axis=1)[:,None]).T
    return np.stack([1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)],1).reshape(-1,3,3)

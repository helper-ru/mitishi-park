"W: real metres, X along the plan, Y up the plan, Z up, origin at F1 (px 452.8,506.1), z=0 local floor"
import sys; _a=sys.argv; sys.argv=['x']
from lib import *; from zB import baseB; from gfit import g
sys.argv=_a
S107=1.07; cB,PB,*_=baseB(); T=cB['dron/fk_01_drone_topdown.jpg']; Z0=-45.055
_o=hit(T,452.8,506.1,Z0)[:2]; _th=np.radians(.35); _R=np.array([[np.cos(_th),-np.sin(_th)],[np.sin(_th),np.cos(_th)]])
def b2w(X): X=np.asarray(X,float); a=-(X[...,:2]-_o)*S107@_R.T; u,v,_,_=proj(T,X); return np.concatenate([a,(S107*(X[...,2]-Z0-g(u,v)))[...,None]],-1)
def W(u,v,hB=0.): "top-down pixel + raw B height"; return b2w(hit(T,u,v,Z0+hB))
def w2b(P): 
    P=np.asarray(P,float); xy=-(P[...,:2]@_R)/S107+_o; z=np.full(P.shape[:-1],Z0)+P[...,2]/S107
    for _ in range(3): X=np.concatenate([xy,z[...,None]],-1); u,v,_a,_b=proj(T,X); z=Z0+P[...,2]/S107+g(u,v)
    return np.concatenate([xy,z[...,None]],-1)
def Wz(u,v,zw): "top-down pixel + W height above the local floor"; return b2w(hit(T,u,v,Z0+g(u,v)+zw/S107))
def px(P,cam=None): u,v,_a,_b=proj(cam or T,w2b(P)); return u,v
cams_w={}

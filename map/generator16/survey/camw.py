from wframe import *
import cv2,json
from PIL import Image
root='/home/user/mytishchi-skatepark/foto_parka/'
out={}
rng=np.random.default_rng(0); Pw=np.column_stack([rng.uniform(-16,48,6000),rng.uniform(-20,36,6000),rng.uniform(0,3,6000)])
for n,c in cB.items():
    q=n.replace('fk/','fk_ramps_sajt/'); w,h=Image.open(root+q).size
    u,v=px(Pw,c); m=(u>0)&(u<w)&(v>0)&(v<h)&np.isfinite(u); A,B=Pw[m].astype(np.float32),np.column_stack([u,v])[m].astype(np.float32)
    K=np.array([[w*.8,0,w/2],[0,w*.8,h/2],[0,0,1.]]); fl=cv2.CALIB_USE_INTRINSIC_GUESS|cv2.CALIB_FIX_ASPECT_RATIO|cv2.CALIB_ZERO_TANGENT_DIST|cv2.CALIB_FIX_K3|cv2.CALIB_FIX_PRINCIPAL_POINT
    e,K,D,r,t=cv2.calibrateCamera([A],[B],(w,h),K,None,flags=fl)
    R=cv2.Rodrigues(r[0])[0]; C=-R.T@t[0][:,0]; print(n,(w,h),m.sum(),'rms',round(e,2),'f',round(K[0,0],1),'D',D.ravel().round(4)[:2],'C',C.round(2))
    out[q]={'size':[w,h],'f':K[0,0],'c':[K[0,2],K[1,2]],'k':D.ravel()[:2].tolist(),'R':R.tolist(),'t':t[0][:,0].tolist()}
json.dump(out,open('/home/user/mytishchi-skatepark/map/generator16/cameras.json','w'),indent=1)

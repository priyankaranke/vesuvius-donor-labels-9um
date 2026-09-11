"""Recover the affine encoded by the official HR/native corresponding meshes."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares

ROOT=Path(__file__).resolve().parent
folder=ROOT/'841-transform'
a=np.stack([np.asarray(Image.open(folder/'hr'/(k+'.tif')),dtype=np.float64) for k in 'xyz'],-1)
b=np.stack([np.asarray(Image.open(folder/'native'/(k+'.tif')),dtype=np.float64) for k in 'xyz'],-1)
y,x=np.mgrid[4:b.shape[0]-4:3,4:b.shape[1]-4:3].astype(float)
xy=np.c_[y.ravel(),x.ravel()];q=b[4:-4:3,4:-4:3].reshape(-1,3)
valid=(q[:,:2]>0).all(1)
xy,q=xy[valid],q[valid]
sy,sx=(np.array(a.shape[:2])-1)/(np.array(b.shape[:2])-1)

def source(parameters,points):
    ys=points[:,0]*parameters[0]+parameters[2]
    xs=points[:,1]*parameters[1]+parameters[3]
    return np.stack([map_coordinates(a[:,:,k],[ys,xs],order=1,mode='nearest') for k in range(3)],-1)

p=source([sy,sx,0,0],xy)
valid_hr=(a[:,:,:2]>0).all(-1).astype(float)
good=(p[:,:2]>0).all(1) & (map_coordinates(valid_hr,[xy[:,0]*sy,xy[:,1]*sx],order=1)>.9999)
xy,q,p=xy[good],q[good],p[good]
# Reject hole-boundary interpolation and independently malformed geometry.
for _ in range(3):
    design=np.c_[p,np.ones(len(p))]
    initial_m=np.linalg.lstsq(design,q,rcond=None)[0]
    err=np.linalg.norm(design@initial_m-q,axis=1)
    good=err<np.percentile(err,80)
    xy,q,p=xy[good],q[good],p[good]
# Fit on alternating rows; every reported validation node is held out.
train=np.arange(len(p))%5!=0
m=np.linalg.lstsq(np.c_[p[train],np.ones(train.sum())],q[train],rcond=None)[0]
initial=np.r_[sy,sx,0,0,m.ravel()]
def residual(params,mask):
    pp=source(params,xy[mask])
    return (np.c_[pp,np.ones(len(pp))]@params[4:].reshape(4,3)-q[mask]).ravel()
lower=np.r_[sy-.1,sx-.1,-5,-5,np.full(12,-np.inf)]
upper=np.r_[sy+.1,sx+.1,5,5,np.full(12,np.inf)]
fit=least_squares(lambda v:residual(v,train),initial,bounds=(lower,upper),loss='soft_l1',f_scale=.1,x_scale='jac',max_nfev=250)
error=np.linalg.norm(residual(fit.x,~train).reshape(-1,3),axis=1)
record=dict(source='Official AWS HR/native w00 mesh pair; affine reconstructed through their corresponding UV grids',
    hr_volume='20260319124803',native_volume='20250821151531',matrix=fit.x[4:].reshape(4,3).T.tolist(),
    native_grid_to_hr_grid=dict(scale_yx=fit.x[:2].tolist(),offset_yx=fit.x[2:4].tolist()),
    heldout_nodes=int((~train).sum()),heldout_error_native_voxels=dict(zip(['median','p95','p99','max'],np.percentile(error,[50,95,99,100]).tolist())),
    fit_success=bool(fit.success))
(folder/'transform.json').write_text(json.dumps(record,indent=2))
print(json.dumps(record,indent=2))

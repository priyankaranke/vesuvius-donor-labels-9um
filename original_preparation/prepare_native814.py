"""Transfer the current official 814 teacher through published 3D geometry to native CT."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
from pathlib import Path
import json,requests,numpy as np,concurrent.futures,time
from PIL import Image
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
Image.MAX_IMAGE_PIXELS=None
ROOT=Path(__file__).resolve().parent
D=ROOT/'sources/814-official';out=ROOT/'prepared/814-native';out.mkdir(parents=True,exist_ok=True)
M=np.array([[-.2565784107362609,-.01750353811241101,.003047343094489681,6206.626964117317],[.01718773217423211,-.25630259719473736,-.0028032312734607248,6169.697706886097],[.0032395930443115924,-.0028930911795679586,.2569927146212754,208.67500071034814]])
def mesh(v):
 a=np.stack([np.array(Image.open(D/('mesh-'+v)/(c+'.tif'))) for c in 'xyz'],-1);return a,np.all(a>=0,axis=-1)
a,av=mesh('20260309142202');b,bv=mesh('20250804134230');axy=np.stack(np.where(av),-1);bxy=np.stack(np.where(bv),-1);ta=a@M[:,:3].T+M[:,3]
dist,idx=cKDTree(ta[av]).query(b[bv]);design=np.column_stack((bxy,np.ones(len(bxy))));init=np.linalg.lstsq(design,axy[idx],rcond=None)[0]
# Fit on interior nodes with a 3D nearest-surface distance <= 4 native voxels.
# Reserve a deterministic fifth of nodes as independent geometry-check locations.
use=(dist<4)&(axy[idx,0]>2)&(axy[idx,0]<a.shape[0]-3)&(axy[idx,1]>2)&(axy[idx,1]<a.shape[1]-3)
train=use&(np.arange(len(use))%5!=0);test=use&~train
# Invalid nodes are excluded again after interpolation, so holes do not pull the fit.
def residual(p,select):
 uv=design[select]@p.reshape(3,2);coords=uv.T
 pred=np.stack([map_coordinates(ta[:,:,k],coords,order=1,mode='nearest') for k in range(3)],-1)
 return pred-b[bv][select]
fit=least_squares(lambda p:residual(p,train).ravel(),init.ravel(),loss='soft_l1',f_scale=.3,max_nfev=80)
A=fit.x.reshape(3,2);errors=np.linalg.norm(residual(A,test),axis=1)
metrics={'fit_nodes':int(train.sum()),'heldout_nodes':int(test.sum()),'heldout_3d_error_native_voxels':dict(zip(['median','p95','p99','max'],map(float,np.percentile(errors,[50,95,99,100])))),'native_mesh_yx1_to_hr_mesh_yx':A.tolist(),'affine_xyz_hr_to_native':M.tolist()}
print(json.dumps(metrics),flush=True)
# Native render uses full mesh canvas: each stored mesh node is at full UV coordinate node / 0.05.
# Source likewise has scale .05, with exactly canvas = mesh dimensions * 20.
H,W=2180,3560;yy,xx=np.mgrid[:H,:W].astype(np.float32);uv=np.stack((yy*.05,xx*.05,np.ones_like(yy)),-1)@A
sy,sx=uv[:,:,0]*20,uv[:,:,1]*20
teacher=np.array(Image.open(D/'teacher-current.tif'));pred=map_coordinates(teacher,[sy,sx],order=1,mode='constant',cval=0)
# Full bilinear support on BOTH meshes is required; holes and borders remain unknown.
valid=map_coordinates(av.astype(np.float32),uv.transpose(2,0,1),order=1,mode='constant')>.999
valid&=map_coordinates(bv.astype(np.float32),[yy*.05,xx*.05],order=1,mode='constant')>.999
pred[~valid]=0;Image.fromarray(pred).save(out/'teacher.png');Image.fromarray(valid.astype(np.uint8)*255).save(out/'geometry-valid.png')
(out/'transfer.json').write_text(json.dumps(metrics,indent=2))
s=json.load(open(ROOT/'catalog.json'))['PHerc0814']['segments']['20260226000000'];d=next(d for d in s['data'] if d['type']=='layers-zarr' and d['parameters']['target_volume']=='20250804134230');url='https://vesuvius-challenge-open-data.s3.amazonaws.com/'+d['origins'][0]['path']+'0/'
aout=np.lib.format.open_memmap(out/'ct.partial.npy',mode='w+',dtype=np.uint8,shape=(28,H,W))
def get(t):
 y,x=t
 for attempt in range(5):
  try:
   r=requests.get(url+'0/'+str(y)+'/'+str(x),timeout=60)
   if r.status_code==404:return # Absent chunks are the documented Zarr fill_value=0.
   r.raise_for_status();break
  except requests.RequestException:
   if attempt==4:raise
   time.sleep(2**attempt)
 arr=np.frombuffer(r.content,np.uint8).reshape(28,128,128);h=min(128,H-y*128);w=min(128,W-x*128);aout[:,y*128:y*128+h,x*128:x*128+w]=arr[:,:h,:w]
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as e:
 for i,_ in enumerate(e.map(get,((y,x) for y in range((H+127)//128) for x in range((W+127)//128)))):
  if i%100==0:print('native CT',i,'/504',flush=True)
aout.flush();(out/'ct.partial.npy').replace(out/'ct.npy')
# Compare published mesh validity against actual rendered support.
ctvalid=(np.max(aout,axis=0)>0)&valid;Image.fromarray(ctvalid.astype(np.uint8)*255).save(out/'geometry-valid.png')
meta=dict(id='814-native',kind='native_low_resolution',shape=[28,H,W],spacing_um=[9.362]*3,source_url=url,source_spacing_um=9.362,source_volume='20250804134230',teacher_volume='20260309142202',split_group='PHerc0814',method='Published native render and 3D-constrained UV affine transfer from the matching official high-resolution teacher',alignment_confidence='medium: published 3D transform and surface mapping checked; cross-scan anatomical registration has not been independently established',native_domain_confidence='high: actual native 113 keV CT',geometry_check=metrics)
(out/'ct-metadata.json').write_text(json.dumps(meta,indent=2));print('COMPLETE native814',flush=True)

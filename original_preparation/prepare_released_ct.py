"""Rebuild XY/Z downsampling from original 65-plane releases (never use broken pyramids)."""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',BLOSC_NTHREADS='1')
import argparse,json,time,threading,concurrent.futures
from pathlib import Path
import requests,numpy as np,numcodecs
from scipy.ndimage import map_coordinates
from huggingface_hub import download_bucket_files
numcodecs.blosc.set_nthreads(1)
ROOT=Path(__file__).resolve().parent
BASE='https://huggingface.co/buckets/scrollprize/datasets/resolve/ink/'
CASES={'9b':('0009b/auto_grown_20250919055754487_inp_hr_2um',2.401),'814':('814/814_46527_2um_try2',2.403),'841-w00':('841/w00',2.403),'841-grow-a':('841/auto_grown_20260220144552896',2.403),'841-grow-b':('841/auto_grown_20260220174252405',2.403)}
CROPS={'841-grow-a':(5888,1792,14208,12160),'841-grow-b':(4480,1280,13696,9088)}
local=threading.local()
def get(url):
 if not hasattr(local,'session'):local.session=requests.Session()
 for attempt in range(6):
  try:
   r=local.session.get(url,timeout=(20,90));r.raise_for_status();return r.content
  except requests.RequestException:
   if attempt==5:raise
   time.sleep(min(20,2**attempt))
def prepare(ident,workers):
 folder,um=CASES[ident];url=BASE+folder+'/'+folder.split('/')[-1]+'.zarr/0/';m=json.loads(get(url+'.zarray'));fullh,fullw=m['shape'][1:];x0,y0,x1,y1=CROPS.get(ident,(0,0,fullw,fullh));h,w=y1-y0,x1-x0;cy,cx=y0//128,x0//128;ny=(h+127)//128;nx=(w+127)//128
 out=ROOT/'prepared'/ident;out.mkdir(parents=True,exist_ok=True)
 if (out/'ct.npy').exists():print(ident,'complete already',flush=True);return
 stage=out/'stage4.npy';exists=stage.exists();a=np.lib.format.open_memmap(stage,mode='r+' if exists else 'w+',dtype=np.uint8,shape=(16,(h+3)//4,(w+3)//4))
 # Completion map is needed for interrupted multi-GB reconstruction, not an extra receipt.
 log=out/'chunks.json';done=set(json.load(open(log))) if log.exists() else set()
 def job(t):
  iy,ix=t;key=iy*nx+ix
  if key in done:return key,0
  b=(cache/('0.'+str(iy)+'.'+str(ix))).read_bytes();raw=numcodecs.get_codec(m['compressor']).decode(b) if m['compressor'] else b
  block=np.frombuffer(raw,np.uint8).reshape(65,128,128)[:64]
  # All 64 source planes contribute, including the surface; plane 64 alone is excluded.
  low=np.rint(block.reshape(16,4,32,4,32,4).mean(axis=(1,3,5))).astype(np.uint8)
  y,x=iy*32,ix*32;hh=min(32,a.shape[1]-y);ww=min(32,a.shape[2]-x);a[:,y:y+hh,x:x+ww]=low[:,:hh,:ww]
  return key,len(b)
 jobs=[(y,x) for y in range(ny) for x in range(nx) if y*nx+x not in done];start=time.time();totalbytes=0
 cache=out/'chunk-cache';cache.mkdir(exist_ok=True)
 for bi in range(0,len(jobs),256):
  batch=jobs[bi:bi+256]
  files=[('ink/'+folder+'/'+folder.split('/')[-1]+'.zarr/0/0.'+str(y+cy)+'.'+str(x+cx),cache/('0.'+str(y)+'.'+str(x))) for y,x in batch]
  # The provider's batch Xet API avoids tens of thousands of per-file resolver requests.
  for attempt in range(6):
   try:
    download_bucket_files('scrollprize/datasets',files,raise_on_missing_files=True,token=False);break
   except RuntimeError as e:
    if attempt==5:raise
    print('Provider download retry',ident,attempt+1,str(e)[:180],flush=True);time.sleep(60*(attempt+1))
  with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
   for key,n in pool.map(job,batch):done.add(key);totalbytes+=n
  a.flush();temp=log.with_suffix('.tmp');temp.write_text(json.dumps(sorted(done)));temp.replace(log)
  for _,f in files:f.unlink()
  print(ident,len(done),'/',ny*nx,round(totalbytes/1e9,2),'GB',round(time.time()-start),'s',flush=True)
 target=9.36;ratio=target/(4*um);oh=int(h*um/target);ow=int(w*um/target)
 # Stage samples represent high-resolution centers 1.5 + 4*k on all axes.
 # Output XY centers tile the original pixel extent; Z centers are symmetric about plane 31.5.
 ys=(np.arange(oh,dtype=np.float32)+.5)*ratio-.5;xs=(np.arange(ow,dtype=np.float32)+.5)*ratio-.5
 yy,xx=np.meshgrid(ys,xs,indexing='ij');ct=np.lib.format.open_memmap(out/'ct.partial.npy',mode='w+',dtype=np.uint8,shape=(16,oh,ow))
 for z in range(16):
  srcz=7.5+(z-7.5)*ratio
  # Separable depth interpolation avoids a giant ZYX coordinate array.
  lo=int(np.floor(srcz));hi=min(15,lo+1);plane=(1-(srcz-lo))*a[lo].astype(np.float32)+(srcz-lo)*a[hi].astype(np.float32)
  map_coordinates(plane,[yy,xx],output=ct[z],order=1,mode='nearest',prefilter=False)
 ct.flush();(out/'ct.partial.npy').replace(out/'ct.npy')
 meta=dict(id=ident,kind='resampled_high_resolution',shape=list(ct.shape),spacing_um=[target]*3,source_spacing_um=um,source_shape=m['shape'],source_crop_xyxy=[x0,y0,x1,y1],source_url=url,source_z_centers=[float(31.5+(z-7.5)*target/um) for z in range(16)],xy_source_center_formula='(output_index + 0.5) * target_um / source_um - 0.5',method='4x4x4 area mean of original planes 0:64, then linear resampling to 9.36 um; original plane 64 omitted',alignment_confidence='high within the released annotation canvas; no cross-scan registration',native_domain_confidence='low: downsampled 77 keV CT is not native 113/116 keV CT',split_group='PHerc'+('0009B' if ident=='9b' else '0814' if ident=='814' else '0841'))
 (out/'ct-metadata.json').write_text(json.dumps(meta,indent=2));print('COMPLETE',ident,ct.shape,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--cases',nargs='+',default=list(CASES));p.add_argument('--workers',type=int,default=8);args=p.parse_args()
 for c in args.cases:prepare(c,args.workers)

from common import *
import cv2, time, torch, sys
from pathlib import Path
from backend.preprocessing.face_parsing import parse_views
from backend.geometry.hrn_head_model import load_hrn_head_model
from backend.geometry.head_fitting import HeadFitter
from backend.reconstruction.adapters.hrn_head import extract_hrn_view_coeffs

class GM:
    device = torch.device("cuda"); last_peak_vram_mb = 0.0
    def run_model(self, mid, load, infer, inference_mode=True):
        return infer(load(self.device, torch.float32))

def hrn_init(vs):
    ids, exps, w, _, _ = extract_hrn_view_coeffs(vs, Path("/app/third_party/hrn"), Path("/models/hrn_head"), GM(), "hrn_head")
    w = np.asarray(w); w/=w.sum()
    return (np.stack(ids)*w[:,None]).sum(0), exps

def overlay(vs, res, model, name):
    tiles=[]
    for v,fv in zip(vs,res.views):
        img=v["rgb"].copy(); h,w=img.shape[:2]
        x=fv.vertices@fv.R.T+fv.t; p=x[:,:2]/x[:,2:]*fv.K[0,0]+fv.K[:2,2]
        sc=600/w; small=cv2.resize(img,(600,int(h*sc)))
        q=(p*sc).astype(int)
        for i in range(0,len(q),7):
            if 0<=q[i,0]<600 and 0<=q[i,1]<small.shape[0]:
                small[q[i,1],q[i,0]] = (0,255,0) if i<35709 else (255,0,255)
        lm=v["landmarks"].landmarks_px[:468,:2]*sc
        for i in res.mp_vertex.nonzero()[0][::3]: cv2.circle(small,tuple(lm[i].astype(int)),1,(255,0,0),-1)
        tiles.append(small)
    H=max(t.shape[0] for t in tiles); tiles=[np.pad(t,((0,H-t.shape[0]),(0,0),(0,0))) for t in tiles]
    cv2.imwrite(str(OUT/name), cv2.cvtColor(np.hstack(tiles),cv2.COLOR_RGB2BGR))

if __name__=="__main__":
    up=sys.argv[1]; vs=load_views(up)
    t=time.time(); labs=parse_views(vs); print("parse",time.time()-t)
    idc,exps=hrn_init(vs)
    model=load_hrn_head_model(); fitter=HeadFitter(model)
    t=time.time(); res=fitter.fit(vs,labs,init_id=idc,init_exp=exps); print("fit",time.time()-t)
    print("\n".join(res.log))
    np.savez(OUT/f"fit_{up}.npz", neutral=res.neutral, mp=res.mp_vertex)
    overlay(vs,res,model,f"fit_{up}.jpg")

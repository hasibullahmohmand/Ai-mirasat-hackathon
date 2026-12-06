from common import *
import sys, cv2, time
from render import sheet
from backend.reconstruction.full_head import build_full_head
up=sys.argv[1]; lim=int(sys.argv[2]) if len(sys.argv)>2 else None
vs=load_views(up, lim); tag=f"{up}_{len(vs)}v"
t=time.time(); out=build_full_head(vs, texture_size=2048); print("total",time.time()-t, out.timings)
print("\n".join(out.fit.log))
np.savez_compressed(OUT/f"head_{tag}.npz", v=out.vertices,f=out.faces,uv=out.uvs,tex=out.texture,obs=out.observed_mask)
cv2.imwrite(str(OUT/f"tex_{tag}.jpg"), cv2.cvtColor(cv2.resize(out.texture,(1024,1024)),cv2.COLOR_RGB2BGR))
im=sheet(out.vertices,out.faces,out.uvs,out.texture.astype(np.float32),size=380)
cv2.imwrite(str(OUT/f"render_{tag}.jpg"), cv2.cvtColor(im,cv2.COLOR_RGB2BGR))

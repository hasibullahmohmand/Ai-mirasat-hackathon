from common import *
import sys,cv2
from render import render
tag=sys.argv[1]; d=np.load(OUT/f"head_{tag}.npz"); v=d["v"]
face=v[v[:,2]>np.percentile(v[:,2],70)]; c=face.mean(0); s=np.ptp(face,0).max()*1.3
ims=[render(v,d["f"],y,0,640,d["uv"],d["tex"].astype(np.float32),c,s) for y in (0,35,-35)]
cv2.imwrite(str(OUT/f"zoom_{tag}.jpg"), cv2.cvtColor(np.hstack(ims),cv2.COLOR_RGB2BGR))

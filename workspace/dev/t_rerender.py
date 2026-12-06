from common import *
import sys,cv2
from render import sheet
tag=sys.argv[1]; d=np.load(OUT/f"head_{tag}.npz")
im=sheet(d["v"],d["f"],d["uv"],d["tex"].astype(np.float32),size=380)
cv2.imwrite(str(OUT/f"render_{tag}.jpg"), cv2.cvtColor(im,cv2.COLOR_RGB2BGR))
cv2.imwrite(str(OUT/f"tex_{tag}.jpg"), cv2.cvtColor(cv2.resize(d["tex"],(1024,1024)),cv2.COLOR_RGB2BGR))

from common import *
import sys, cv2
from render import sheet
from backend.geometry.hrn_head_model import load_hrn_head_model
m=load_hrn_head_model(); up=sys.argv[1]
d=np.load(OUT/f"fit_{up}.npz"); F=m.split_to_orig[m.faces]
rows=[sheet(m.mean,F,size=300), sheet(d["neutral"],F,size=300)]
cv2.imwrite(str(OUT/f"shape_{up}.jpg"), cv2.cvtColor(np.vstack(rows),cv2.COLOR_RGB2BGR))

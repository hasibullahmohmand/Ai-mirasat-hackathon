from common import *
import cv2
from backend.preprocessing.face_parsing import parse_views
rng = np.random.default_rng(1); pal = rng.integers(0,255,(19,3)).astype(np.uint8); pal[0]=0
for up in ["7443aa1b6319","3c049bbaf327"]:
    vs = load_views(up)
    print(up, [(v["view_id"][-6:], round(v["yaw"]), v["width"]) for v in vs])
    labs = parse_views(vs)
    tiles=[]
    for v,l in zip(vs,labs):
        ov = (0.5*v["rgb"]+0.5*pal[l]).astype(np.uint8)
        tiles.append(cv2.resize(ov,(300,int(300*v["height"]/v["width"]))))
    cv2.imwrite(str(OUT/f"parse_{up}.jpg"), cv2.cvtColor(np.hstack(tiles),cv2.COLOR_RGB2BGR))
    print("labels present", [sorted(set(np.unique(l))) for l in labs])

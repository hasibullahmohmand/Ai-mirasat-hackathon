import sys, json, numpy as np, cv2
from render import rot
jd=sys.argv[1]; m=np.load(f"/app/workspace/jobs/{jd}/mesh_data.npz"); meta=json.load(open(f"/app/workspace/jobs/{jd}/metadata.json"))
v=m["vertices"]; L={k:np.array(p) for k,p in meta["landmarks_3d"].items()}
print("scale",meta["scale_to_mm"], "ipd", np.linalg.norm((L["eye_left_outer"]+L["eye_left_inner"])/2-(L["eye_right_outer"]+L["eye_right_inner"])/2))
tiles=[]
for yaw in (0,90):
    R=rot(yaw,0); c=L["nose_tip"]; P=(v-c)@R.T; Q={k:(p-c)@R.T for k,p in L.items()}
    img=np.full((600,600,3),20,np.uint8); s=6
    sel=np.abs(P[:,2 if yaw==0 else 0])<200
    for p in P[::3]: 
        x,y=int(300+p[0]*s),int(300-p[1]*s)
        if 0<=x<600 and 0<=y<600 and (yaw!=0 or p[2]>-40): img[y,x]=(90,90,90)
    for k,q in Q.items():
        x,y=int(300+q[0]*s),int(300-q[1]*s); cv2.circle(img,(x,y),3,(0,255,255),-1); cv2.putText(img,k[:9],(x+3,y),0,0.3,(255,255,255),1)
    tiles.append(img)
cv2.imwrite(f"/app/workspace/dev/out/lms_{jd}.jpg",np.hstack(tiles))

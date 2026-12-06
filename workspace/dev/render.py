import numpy as np, cv2, math
def rot(yaw, pitch):
    cy,sy=math.cos(math.radians(yaw)),math.sin(math.radians(yaw)); cp,sp=math.cos(math.radians(pitch)),math.sin(math.radians(pitch))
    Ry=np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]]); Rx=np.array([[1,0,0],[0,cp,-sp],[0,sp,cp]]); return Rx@Ry
def render(v, f, yaw=0, pitch=0, size=420, uv=None, tex=None, center=None, span=None):
    """Painter's-algorithm renderer: shaded, or textured with per-pixel UV interpolation."""
    center = v.mean(0) if center is None else center
    span = (np.ptp(v,0).max() if span is None else span)
    vr=(v-center)@rot(yaw,pitch).T
    fl=size*2.2; d=fl*span/size*1.25
    z=d-vr[:,2]; px=size/2+fl*vr[:,0]/z; py=size/2-fl*vr[:,1]/z
    tri=vr[f]; n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]); n/=np.linalg.norm(n,axis=1,keepdims=True)+1e-9
    keep=np.where(n[:,2]>0)[0]; order=keep[np.argsort(-z[f[keep]].mean(1))]
    img=np.full((size,size,3),24,np.uint8); idb=np.zeros((size,size),np.int32)-1
    P=np.stack([px,py],1)
    for t in order: cv2.fillConvexPoly(idb,np.round(P[f[t]]*4).astype(np.int32),int(t),shift=2)
    ys,xs=np.nonzero(idb>=0); t=idb[ys,xs]
    light=np.array([0.3,0.4,0.87]); sh=np.clip(n[t]@light,0.15,1)
    if tex is None:
        img[ys,xs]=(np.clip(60+170*sh,0,255)[:,None]*np.array([1,0.93,0.86])).astype(np.uint8)
        return img
    a,b,c=P[f[t,0]],P[f[t,1]],P[f[t,2]]; q=np.stack([xs,ys],1)+0.5
    v0,v1,v2=b-a,c-a,q-a; den=v0[:,0]*v1[:,1]-v1[:,0]*v0[:,1]; den=np.where(abs(den)<1e-9,1e-9,den)
    w1=(v2[:,0]*v1[:,1]-v1[:,0]*v2[:,1])/den; w2=(v0[:,0]*v2[:,1]-v2[:,0]*v0[:,1])/den; w0=1-w1-w2
    W=np.clip(np.stack([w0,w1,w2],1),0,1); W/=W.sum(1,keepdims=True)
    u=(W[:,:,None]*uv[f[t]]).sum(1); H,Wd=tex.shape[:2]
    ux=(u[:,0]*(Wd-1)).astype(np.float32); uy=((1-u[:,1])*(H-1)).astype(np.float32)
    col=np.concatenate([cv2.remap(tex,ux[s:s+30000].reshape(-1,1),uy[s:s+30000].reshape(-1,1),cv2.INTER_LINEAR).reshape(-1,3) for s in range(0,len(ux),30000)])
    img[ys,xs]=np.clip(col*(0.75+0.25*sh[:,None]),0,255).astype(np.uint8)
    return img
VIEWS=[("front",0,0),("right45",45,0),("right90",90,0),("left45",-45,0),("left90",-90,0),("bottom",0,-50),("back",180,0)]
def sheet(v,f,uv=None,tex=None,size=360,views=VIEWS):
    c=v.mean(0); s=np.ptp(v,0).max()
    tiles=[]
    for name,y,p in views:
        im=render(v,f,y,p,size,uv,tex,c,s); cv2.putText(im,name,(8,22),0,0.6,(255,255,255),1); tiles.append(im)
    return np.hstack(tiles)

# ---- GPU path (nvdiffrast): same camera model as `render`, ~100x faster
_cpu_render = render
def render(v, f, yaw=0, pitch=0, size=420, uv=None, tex=None, center=None, span=None):
    try:
        import torch, nvdiffrast.torch as dr
        from backend.geometry import nvdr
        if not nvdr.available(): raise ImportError
    except Exception:
        return _cpu_render(v, f, yaw, pitch, size, uv, tex, center, span)
    center = v.mean(0) if center is None else center
    span = (np.ptp(v, 0).max() if span is None else span)
    vr = (v - center) @ rot(yaw, pitch).T
    fl = size * 2.2; d = fl * span / size * 1.25
    dev = torch.device("cuda")
    # camera looks down -z: OpenCV cam coords x right, y down, z forward
    xc = np.stack([vr[:, 0], -vr[:, 1], d - vr[:, 2]], 1).astype(np.float32)
    K = torch.tensor([[fl, 0, size / 2], [0, fl, size / 2], [0, 0, 1]], dtype=torch.float32, device=dev)
    x = torch.from_numpy(xc).to(dev); fc = torch.from_numpy(f.astype(np.int32)).to(dev)
    clip = nvdr.to_clip(x, K, size, size)[None].contiguous()
    rast, _ = dr.rasterize(nvdr.context(), clip, fc, resolution=[size, size])
    tri = np.cross(vr[f[:, 1]] - vr[f[:, 0]], vr[f[:, 2]] - vr[f[:, 0]]); tri /= np.linalg.norm(tri, axis=1, keepdims=True) + 1e-9
    light = np.array([0.3, 0.4, 0.87]); sh = np.clip(tri @ light, 0.15, 1).astype(np.float32)
    tid = rast[0, ..., 3].long() - 1; mask = (tid >= 0).cpu().numpy()
    shade = np.zeros((size, size), np.float32); tn = tid.cpu().numpy(); shade[mask] = sh[tn[mask]]
    img = np.full((size, size, 3), 24, np.uint8)
    if tex is None:
        img[mask] = (np.clip(60 + 170 * shade[mask], 0, 255)[:, None] * np.array([1, 0.93, 0.86])).astype(np.uint8)
        return img
    uvt = torch.from_numpy(np.stack([uv[:, 0], 1 - uv[:, 1]], 1).astype(np.float32)).to(dev)
    uvi, _ = dr.interpolate(uvt[None].contiguous(), rast, fc)
    tt = torch.from_numpy(np.ascontiguousarray(tex.astype(np.float32))).to(dev)[None]
    col = dr.texture(tt.contiguous(), uvi, filter_mode="linear")[0].cpu().numpy()
    img[mask] = np.clip(col[mask] * (0.75 + 0.25 * shade[mask][:, None]), 0, 255).astype(np.uint8)
    return img

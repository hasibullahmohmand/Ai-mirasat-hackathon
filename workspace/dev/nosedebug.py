"""Debug maps on the nose underside: python nosedebug.py <upload> <tag> -> bench/nose_debug.jpg (local only)."""
import sys, json
sys.path.insert(0, "/app")
import numpy as np, cv2
from pathlib import Path
from render import render
from backend.geometry.hrn_head_model import load_hrn_head_model
from backend.reconstruction import full_head as fh
from backend.texture.fusion import rasterize_uv
OUT = Path("/app/workspace/dev/bench"); summ = json.loads((OUT/"summary.json").read_text())
jd = Path("/app/workspace/jobs")/summ[f"{sys.argv[1]}|hrn_head|{sys.argv[2]}"]["job"]
m = np.load(jd/"mesh_data.npz"); v, f, uv = m["vertices"], m["faces"], m["uvs"]
model = load_hrn_head_model()
v, f, uv = v[:len(model.split_to_orig)], model.faces, model.uvs
V = np.zeros((model.n_vertices, 3), np.float32); V[model.split_to_orig] = v
import time; t0 = time.time()
N = fh._vertex_normals(model, V); ao = fh._ambient_occlusion(model, V, N); print("AO sec", round(time.time() - t0, 2))
cav = (1 - ao) * 2.5
r5 = fh._nose_underside(model, V, N, ao); print("region5", r5.sum(), "AO pct", np.percentile(ao[r5], [5, 50, 90]).round(2))
ear = fh._ear_vertices(model); print("ear AO pct", np.percentile(ao[ear], [5, 50, 90]).round(2), "face", np.percentile(ao[:35709], [5, 50]).round(2))
S = 1024; ras = rasterize_uv(model.uvs, model.faces, S)
def tex_of(x):
    t = fh._texel_scalar(model, x.astype(np.float32), ras); return np.repeat(np.clip(t, 0, 1)[..., None] * 255, 3, 2)
obs = cv2.resize(cv2.imread(str(jd/"observed_mask.png"), 0), (S, S)).astype(np.float32)
obs3 = np.repeat(obs[..., None], 3, 2)
texture = cv2.cvtColor(cv2.imread(str(jd/"texture.png")), cv2.COLOR_BGR2RGB).astype(np.float32)
tip = v[np.argmax(v[:, 2])]; c = tip - np.array([0, 8.0, 12.0])
m2 = np.load(jd/"mesh_data.npz")
row = [render(m2["vertices"], m2["faces"], 0, -55, 360, m2["uvs"], texture, c, 55.0)]
row += [render(v, f, 0, -55, 360, uv, t, c, 55.0) for t in (tex_of(cav / 2.5), tex_of(r5), obs3)]
cv2.imwrite(str(OUT/"nose_debug.jpg"), cv2.cvtColor(np.hstack(row), cv2.COLOR_RGB2BGR))

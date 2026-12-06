"""Close-up ear/neck renders of benchmark jobs: python earview.py <tag> [<tag>...] (local only, gitignored output)."""
import sys, json
sys.path.insert(0, "/app")
import numpy as np, cv2
from pathlib import Path
from render import render
OUT = Path("/app/workspace/dev/bench"); summ = json.loads((OUT/"summary.json").read_text())
rows = []
for key, val in summ.items():
    up, wf, tag = key.split("|")
    if wf != "hrn_head" or tag not in sys.argv[1:] or val.get("status") != "completed":
        continue
    jd = Path("/app/workspace/jobs")/val["job"] if (Path("/app/workspace/jobs")/val["job"]).exists() else None
    if jd is None:
        jd = next(Path("/app/workspace").rglob(val["job"]), None)
    m = np.load(jd/"mesh_data.npz"); tex = cv2.cvtColor(cv2.imread(str(jd/"texture.png")), cv2.COLOR_BGR2RGB).astype(np.float32)
    v, f, uv = m["vertices"], m["faces"], m["uvs"]
    ims = []
    for yaw, sx in ((90, -1), (-90, 1)):
        side = v[(np.sign(v[:, 0]) == sx) & (np.abs(v[:, 0]) > np.percentile(np.abs(v[:, 0]), 85))]
        c = np.median(side, 0); ims.append(render(v, f, yaw, 0, 420, uv, tex, c, 110.0))
    tip = v[np.argmax(v[:, 2])]  # nose tip (most forward vertex)
    c = tip - np.array([0, 8.0, 12.0])
    for yaw, pitch in ((0, -55), (35, -25), (0, -15)):
        ims.append(render(v, f, yaw, pitch, 420, uv, tex, c, 55.0))
    r = np.hstack(ims); cv2.putText(r, f"{up[:4]} {tag}", (6, 22), 0, 0.7, (255, 255, 0), 2); rows.append(r)
cv2.imwrite(str(OUT/"ears_cmp.jpg"), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
print(len(rows), "rows")

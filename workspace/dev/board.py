"""Stack per-workflow sheets into one comparison board with the input photos on top."""
import sys, json, glob, cv2, numpy as np
from pathlib import Path
sys.path.insert(0, "/app/workspace/dev")
from common import load_views
B = Path("/app/workspace/dev/bench"); up = sys.argv[1]; tag = sys.argv[2]; suffix = sys.argv[3] if len(sys.argv) > 3 else ""
summ = json.loads((B/"summary.json").read_text())
rows = []
vs = load_views(up)
photos = [cv2.resize(v["rgb"], (int(340*v["width"]/v["height"]), 340)) for v in vs]
top = np.hstack(photos); W = 340*7
top = np.pad(top, ((0, 0), (0, max(0, W-top.shape[1])), (0, 0)))[:, :W]
cv2.putText(top, "INPUT PHOTOS", (W-300, 40), 0, 1.0, (255, 255, 0), 2); rows.append(cv2.cvtColor(top, cv2.COLOR_RGB2BGR))
for f in sorted(glob.glob(str(B/f"{up}_*_{tag}{suffix}.jpg"))):
    if f.endswith("_zoom.jpg") and not suffix: continue
    im = cv2.imread(f); rows.append(cv2.resize(im, (W, int(im.shape[0]*W/im.shape[1]))))
cv2.imwrite(str(B/f"BOARD_{up}_{tag}{suffix}.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
print(f"{'workflow':22s} {'status':10s} {'sec':>6s} {'evid_pts':>8s} {'evid_rmse':>9s} {'reproj_px':>18s} {'tex_obs':>7s}")
for k, r in summ.items():
    u, wf, t = k.split("|")
    if u != up or t != tag: continue
    fh = r.get("full_head") or {}
    print(f"{wf:22s} {r['status']:10s} {r.get('sec',0):6.1f} {fh.get('evidence_points',0):8d} {str(fh.get('evidence_rmse_mm')):>9s} {str(fh.get('reprojection_px')):>18s} {fh.get('texture_observed_ratio',0):7.3f}" if r['status']=='completed' else f"{wf:22s} {r['status']:10s} {r.get('error','')[:120]}")

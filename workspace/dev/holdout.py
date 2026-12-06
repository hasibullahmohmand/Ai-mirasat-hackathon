"""Held-out-view geometry evaluation: run a workflow on N-1 photos, score on the unseen photo."""
import sys, json, shutil, time, uuid
sys.path.insert(0, "/app"); sys.path.insert(0, "/app/workspace/dev")
import numpy as np, cv2, torch
from pathlib import Path
from common import load_views
from backend.reconstruction.manager import get_reconstruction_manager
from backend.geometry.hrn_head_model import load_hrn_head_model, MP_TO_IBUG68, BFM_FACE_VERTS
from backend.preprocessing.face_parsing import parse_views, SKIN_LABELS, L
from backend.geometry import nvdr

UP = Path("/app/workspace/uploads"); OUTF = Path("/app/workspace/dev/bench/holdout.json")
STABLE = list(range(17, 27)) + list(range(27, 36)) + [36, 39, 42, 45]   # brows, nose, eye corners

def make_subset(upload, keep_slots):
    meta = json.loads((UP/upload/"upload_meta.json").read_text())
    new = "ho" + uuid.uuid4().hex[:10]; d = UP/new; d.mkdir()
    imgs = {}
    for slot, info in meta["images"].items():
        if slot in keep_slots:
            src = Path(info["path"]); src = src if src.is_absolute() else Path("/app")/src
            if not src.exists(): src = UP/upload/Path(info["path"]).name
            dst = d/src.name; shutil.copy(src, dst); imgs[slot] = dict(info, path=str(dst))
    meta = dict(meta, images=imgs, video=None); (d/"upload_meta.json").write_text(json.dumps(meta))
    return new

def score(verts_render, view, parsing):
    m = load_hrn_head_model()
    o2r = np.zeros(m.n_vertices, np.int64); o2r[m.split_to_orig[::-1]] = np.arange(len(m.split_to_orig))[::-1]
    kp = verts_render[o2r[m.keypoints68]]
    p2 = view["landmarks"].landmarks_px[:468, :2][MP_TO_IBUG68]
    w, h = view["width"], view["height"]; f = 26.0/43.27*np.hypot(w, h)
    K = np.array([[f, 0, w/2], [0, f, h/2], [0, 0, 1]])
    ok, rv, tv = cv2.solvePnP(kp[STABLE].astype(np.float64), p2[STABLE].astype(np.float64), K, None, flags=cv2.SOLVEPNP_EPNP)
    ok, rv, tv = cv2.solvePnP(kp[STABLE].astype(np.float64), p2[STABLE].astype(np.float64), K, None, rv, tv, True, flags=cv2.SOLVEPNP_ITERATIVE)
    R, _ = cv2.Rodrigues(rv); t = tv.reshape(3)
    proj = (kp @ R.T + t); proj = proj[:, :2]/proj[:, 2:]*f + K[:2, 2]
    iod = np.linalg.norm(p2[36] - p2[45])
    nme_stable = float(np.linalg.norm(proj[STABLE]-p2[STABLE], axis=1).mean()/iod)
    nme_nose = float(np.linalg.norm(proj[27:36]-p2[27:36], axis=1).mean()/iod)
    nme_jaw = float(np.linalg.norm(proj[:17]-p2[:17], axis=1).mean()/iod)
    # face silhouette IoU (hair ignored)
    dev = torch.device("cuda"); x = torch.tensor(verts_render @ R.T + t, dtype=torch.float32, device=dev)
    attr = torch.tensor((m.split_to_orig < BFM_FACE_VERTS).astype(np.float32)[:, None], device=dev)
    fcs = torch.tensor(m.faces, dtype=torch.int32, device=dev)
    sc = min(1.0, 1024/max(w, h)); rw, rh = int(w*sc), int(h*sc)
    img, tri, _ = nvdr.render_attr(x, fcs, torch.tensor(K, dtype=torch.float32, device=dev), w, h, attr, (rh, rw), antialias=False)
    pred = (img[..., 0] > 0.5).cpu().numpy()
    lab = cv2.resize(parsing, (rw, rh), interpolation=cv2.INTER_NEAREST)
    gt = np.isin(lab, SKIN_LABELS); valid = ~np.isin(lab, [L["hair"], L["eyeglasses"], L["hat"]])
    iou = float((pred & gt & valid).sum() / max(1, ((pred | gt) & valid).sum()))
    return dict(nme_stable=round(nme_stable, 4), nme_nose=round(nme_nose, 4), nme_jaw=round(nme_jaw, 4), iou_face=round(iou, 4))

if __name__ == "__main__":
    upload, holdout_slot, wfs, tag = sys.argv[1], sys.argv[2], sys.argv[3].split(","), sys.argv[4]
    views = load_views(upload); hv = [v for v in views if v["view_id"] == holdout_slot][0]
    parsing = parse_views([hv])[0]
    sub = make_subset(upload, [v["view_id"] for v in views if v["view_id"] != holdout_slot])
    res = json.loads(OUTF.read_text()) if OUTF.exists() else {}
    mgr = get_reconstruction_manager()
    for wf in wfs:
        t0 = time.time(); job = mgr.start_reconstruction(sub, wf, texture_resolution=1024); mgr.wait_for_job(job.job_id)
        key = f"{upload}|{holdout_slot}|{wf}|{tag}"
        if job.status != "completed":
            res[key] = {"status": job.status, "error": (job.error or "")[:200]}; print(wf, "FAILED", job.error)
        else:
            v = np.load(Path(job.job_dir)/"mesh_data.npz")["vertices"]
            if len(v) != len(load_hrn_head_model().split_to_orig):
                res[key] = {"status": "skipped", "error": f"topology {len(v)}"}; print(wf, "skip topology"); continue
            s = score(v, hv, parsing); s["sec"] = round(time.time()-t0, 1); res[key] = s; print(wf, s)
        OUTF.write_text(json.dumps(res, indent=1))
    shutil.rmtree(UP/sub, ignore_errors=True)

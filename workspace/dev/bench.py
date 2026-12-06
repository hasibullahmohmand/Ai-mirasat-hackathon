"""Run workflows through the real ReconstructionManager and render identical comparison sheets."""
import sys, json, time, traceback
sys.path.insert(0, "/app")
import numpy as np, cv2
from pathlib import Path
from render import sheet, render
from backend.reconstruction.manager import get_reconstruction_manager
OUT = Path("/app/workspace/dev/bench"); OUT.mkdir(parents=True, exist_ok=True)
upload = sys.argv[1]; wfs = sys.argv[2].split(","); tag = sys.argv[3] if len(sys.argv) > 3 else "new"
mgr = get_reconstruction_manager()
summary = json.loads((OUT/"summary.json").read_text()) if (OUT/"summary.json").exists() else {}
for wf in wfs:
    key = f"{upload}|{wf}|{tag}"
    t0 = time.time()
    try:
        job = mgr.start_reconstruction(upload, wf, texture_resolution=2048)
        mgr.wait_for_job(job.job_id)
        dt = time.time() - t0
        if job.status != "completed":
            summary[key] = {"status": job.status, "error": (job.error or "")[:300]}; print(wf, "FAILED", job.error); continue
        jd = Path(job.job_dir); m = np.load(jd/"mesh_data.npz"); meta = json.loads((jd/"metadata.json").read_text())["metadata"]
        tex = cv2.cvtColor(cv2.imread(str(jd/"texture.png")), cv2.COLOR_BGR2RGB).astype(np.float32)
        v, f, uv = m["vertices"], m["faces"], m["uvs"]
        img = sheet(v, f, uv, tex, size=340)
        cv2.putText(img, f"{wf} [{tag}] {dt:.0f}s", (8, 330), 0, 0.7, (255, 255, 0), 2)
        cv2.imwrite(str(OUT/f"{upload}_{wf}_{tag}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        face = v[v[:, 2] > np.percentile(v[:, 2], 70)]; c = face.mean(0); s = np.ptp(face, 0).max()*1.3
        z = np.hstack([render(v, f, y, 0, 520, uv, tex, c, s) for y in (0, 40, -40, 90)])
        cv2.imwrite(str(OUT/f"{upload}_{wf}_{tag}_zoom.jpg"), cv2.cvtColor(z, cv2.COLOR_RGB2BGR))
        summary[key] = {"status": "completed", "sec": round(dt, 1), "verts": int(len(v)),
                        "coverage": meta.get("texture_coverage_ratio"), "full_head": meta.get("full_head"),
                        "reproj_px": meta.get("mean_reprojection_error_px"), "job": job.job_id}
        print(wf, "OK", round(dt, 1), "s", json.dumps(meta.get("full_head", {}))[:300])
    except Exception as e:
        traceback.print_exc(); summary[key] = {"status": "error", "error": str(e)[:300]}
    (OUT/"summary.json").write_text(json.dumps(summary, indent=1))

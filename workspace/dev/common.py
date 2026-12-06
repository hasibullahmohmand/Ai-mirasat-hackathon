import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/app")
from backend.preprocessing.face_detection import load_and_check_image
from backend.preprocessing.landmarks import extract_landmarks
from backend.preprocessing.head_pose import estimate_head_pose
from backend.preprocessing.image_quality import compute_sharpness_laplacian

OUT = Path("/app/workspace/dev/out"); OUT.mkdir(parents=True, exist_ok=True)

def load_views(upload_id, limit=None):
    meta = json.loads(Path(f"/app/workspace/uploads/{upload_id}/upload_meta.json").read_text())
    views = []
    for slot, info in list(meta["images"].items())[:limit]:
        p = Path(info["path"]);  p = p if p.is_absolute() else Path("/app") / p
        if not p.exists(): p = Path(f"/app/workspace/uploads/{upload_id}") / Path(info["path"]).name
        im = load_and_check_image(p); lms = extract_landmarks(im.rgb)
        if not lms.usable_for_reconstruction: continue
        pose = estimate_head_pose(lms, im.width, im.height)
        views.append(dict(view_id=slot, slot=slot, path=p, rgb=im.rgb, width=im.width, height=im.height,
            yaw=pose.yaw if pose else 0.0, pitch=pose.pitch if pose else 0.0, roll=pose.roll if pose else 0.0,
            blur_score=compute_sharpness_laplacian(im.rgb, lms.bbox), landmarks=lms))
    return views

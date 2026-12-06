# NoseLab — 3D Facial Reconstruction & Interactive Rhinoplasty Studio

Local GPU web application that turns phone photos or a short head-turn video into a personalized, textured 3D head, then lets you reshape the nose in real time in millimetres and degrees.

**Team:** [Takım adı] · [Ad Soyad · Ad Soyad · Ad Soyad · Ad Soyad] · **Repo:** [Repo linki]

### Özet (TR)

NoseLab, aynı kişinin telefon fotoğraflarından ya da kısa bir baş çevirme videosundan dokulu, kişiye özel bir 3D kafa üretir ve burnu milimetre/derece cinsinden düzenlemeyi sağlar. 16 rekonstrüksiyon iş akışı tanımlı; bunların **13'ü bu donanımda çalışıyor**. Sorun bir kombinasyon problemi: çok açılı nokta haritası modelleri (VGGT, DVLT, MapAnything, DA3) derinliği iyi verir ama tam kafa ve doku vermez; yüz modelleri (GNM, Pixel3DMM, HRN) tam kafa verir ama burun kişiye tam uymaz. Bu yüzden farklı omurga + yüz uyumu kombinasyonları denedik ve hepsinin üzerine ortak bir tam kafa uyumu (HRN 3DMM) ve çok açılı doku füzyonu ekledik. Burun hatası en düşük olan **MapAnything + GNM** önerilen akıştır. Model eğitilmedi; tüm modeller hazır ağırlıklarla çalışır. Tüm işlem yereldir, kişisel veriler tek tuşla silinir.

---

## Contents

1. [Key features](#key-features)
2. [How it works](#how-it-works)
3. [Workflows](#workflows)
4. [Millimetre scale and measurements](#millimetre-scale-and-measurements)
5. [Speed and hardware](#speed-and-hardware)
6. [Capture guide](#capture-guide)
7. [Setup and quick start](#setup--quick-start)
8. [Using the app](#using-the-app)
9. [API](#api)
10. [Model licences](#model-license--commercial-use-declarations)
11. [Limitations](#limitations)
12. [Project structure and testing](#project-structure--testing)
13. [Personal data protection](#personal-data-protection)

---

## Key Features

- **13 working reconstruction workflows** (16 configured; see [Workflows](#workflows)), plus custom `backbone + fitting` combinations. Each one is selectable in the UI.
- **Photos or video:** 1–10 photos from any angle, a short head-turn video on its own, or both.
- **Full head on one topology:** every workflow ends on the same 37k-vertex HRN full-head mesh (face, ears, skull, neck), so the nose tools and exports behave the same whatever model produced the shape.
- **Photographic texture:** multi-view texture fusion with exact visibility (nvdiffrast), face-parsing masks (FaRL) that keep background, clothing and hair off the skin, multiband blending, and an `observed_mask.png` showing which texels were photographed and which were estimated.
- **12 interactive rhinoplasty sliders:**
  - **6 mandatory:** dorsal hump (−4/+2 mm), tip projection (±4 mm), tip rotation (±15°), tip width (−3/+1 mm), alar base width (−4/+2 mm), bridge width (±2 mm).
  - **6 additional:** radix height (±3 mm), nose length (±5 mm), columella (±3 mm), nostril flare (±2 mm), crooked nose correction (0–100 %), supratip break (±2 mm).
- **6 standard camera views and 6 comparison modes:**
  - Views (keys `1`–`6`): front 0°, right +45°, right +90°, left −45°, left −90°, bottom. Picking a nose tool moves the camera to the view where that change shows best.
  - Modes: after, before, side-by-side (synced cameras), wipe curtain, ghost overlay, and a millimetre displacement heatmap (Turbo or colour-blind-safe Viridis).
- **Measurements and export:**
  - Live table of 8 measurements: nasofrontal and nasolabial angles, nose length, tip projection, tip width, alar base width, bridge width, and maximum displacement.
  - Export: `original.glb`, `modified.glb`, `model.obj`, `model.mtl`, `texture.png`, `changes.json`, `measurements.json`, `metadata.json`, a 6-view before/after `comparison.png` and `comparison.pdf`, and a ZIP of everything.
- **Turkish/English UI**, dark and light themes, fully local processing, and one-click deletion of all personal data.

---

## How it works

The problem is a combination of two weaknesses. Multi-view point-map models (VGGT, DVLT, MapAnything, DA3, VGGT-Omega) measure depth well, but they give a partial, noisy face with no ears, skull or clean texture. Face models (GNM, Pixel3DMM, HRN, FLAME) give a complete, clean head, but on their own the nose drifts toward an average shape. We tried different **backbone + face-fitting** combinations and put the same shared stage after every one of them:

| Step | What happens | Model / library | Why |
|---|---|---|---|
| 1. Input | Photos, and/or the best frames from a head-turn video | OpenCV, MediaPipe | Video frames are scored for sharpness, open eyes, closed mouth and steady head tilt; the best frame near 0°, ±30°, ±45°, ±60° is kept |
| 2. Alignment | 478 face landmarks, head pose, face parsing | MediaPipe Face Landmarker, FaRL (Facer) | Landmarks drive fitting and camera solving; parsing labels skin, hair, ears, eyes and lips |
| 3. 3D shape | The selected workflow builds the face geometry | One of the 13 workflows below | Gives each workflow's own depth evidence for the face |
| 4. Full-head fit | One shared identity is fitted to all views, with a separate expression and pose per view, then refined with per-vertex offsets | HRN full-head 3DMM, nvdiffrast, PyTorch | Ears, skull and neck follow the same identity as the face; per-view expression stops blinks and mouth movement from distorting the eyes and lips |
| 5. Skin texture | Each photo is projected with exact visibility, masked by face parsing, then multiband-blended | nvdiffrast, FaRL, our fusion code | Sharp eyes and lips without ghosting; no clothing or background on the skin; unseen areas colour-matched to the subject |
| 6. Nose tools | 12 sliders move anatomical nose regions | Our deformation code (smooth Wendland C² region weights) | Smooth, symmetric changes that stay inside the nose; values are in mm and degrees |
| 7. Export | Meshes, texture, measurements, comparison images | trimesh, Three.js | GLB/OBJ for other tools, JSON for the change record |

Key rule in step 4: **the photos decide what the camera sees in the image plane; the 3D models only add depth.** Point-map models tend to make faces wider and flatter, so their geometry may only move the face along the camera's viewing direction. Details, measurements and the history of each fix are in [`docs/full_head_reconstruction.md`](docs/full_head_reconstruction.md).

**No model was trained.** Every model uses its published pre-trained weights. There is no per-person training at test time: the fitting in step 4 is an optimisation that runs inside each job, so its time is included in the job time.

---

## Workflows

`scripts/verify_models.py` reports 16 configured workflows. **13 run on our hardware.** Benchmark: one photo is held out, the head is rebuilt from the rest and scored on the unseen photo. Errors are normalised by the outer-eye-corner distance (lower is better). Two volunteers; differences under about 0.003 are noise. Full protocol: [`docs/full_head_reconstruction.md` §5](docs/full_head_reconstruction.md#5-benchmark).

| Workflow (`id`) | Combination | Nose error ↓ | Landmark error ↓ | Face overlap ↑ | Time (s) |
|---|---|---:|---:|---:|---:|
| **MapAnything + GNM Head** (`mapanything_gnm`) — **recommended** | Meta point maps + Google GNM head | **0.0273** | 0.0331 | 0.916 | 53 |
| Depth Anything 3 + Pixel3DMM (`da3_pixel3dmm`) | ByteDance depth + TUM UV/normal fit | 0.0330 | 0.0397 | 0.917 | 42 |
| FLAME Landmark & Profile Fit (`pixel3dmm_flame`) | FLAME fitted to landmarks + nose profile | 0.0358 | 0.0357 | 0.914 | 36 |
| NoseLab built-in (`mediapipe_mv_fusion`) | MediaPipe multi-view + nose silhouette, no extra weights | 0.0359 | 0.0361 | 0.915 | 36 |
| HRN Head (`hrn_head`) — fast fallback | Alibaba HRN | 0.0359 | **0.0320** | 0.898 | 37 |
| UVFaceFusion (`uvfacefusion`) | Tsinghua VGGT + Pixel3DMM UV fusion | 0.0369 | 0.0359 | 0.920 | 59 |
| DVLT + GNM Head (`dvlt_gnm`) | NVIDIA point maps + GNM | 0.0378 | 0.0409 | 0.919 | 40 |
| DVLT + Pixel3DMM (`dvlt_pixel3dmm`) | NVIDIA point maps + Pixel3DMM | 0.0388 | 0.0418 | 0.916 | 42 |
| VGGTFace (`vggtface`) | Tsinghua VGGT + TopBA | 0.0393 | 0.0373 | **0.935** | 56 |
| VGGT + GNM Head (`vggt_gnm`) | Meta VGGT + GNM | 0.0394 | 0.0374 | 0.935 | 49 |
| MV-HRN (`mv_hrn`) | Joint multi-view HRN | 0.0396 | 0.0335 | 0.931 | 38 |
| VGGT-Omega + Pixel3DMM (`omega_pixel3dmm`) | Meta VGGT-Omega + Pixel3DMM | 0.0397 | 0.0354 | 0.918 | 57 |
| FLAME + RealDenseFace (`flame_realdenseface`) | Dense UV + relative depth | 0.0509 | 0.0395 | 0.859 | 40 |

**Not working on this setup (excluded):**

| Workflow | Reason |
|---|---|
| Maxine (`maxine`) | NVIDIA Maxine AR SDK does not support this GPU |
| DVLT + Maxine (`dvlt_maxine`) | Depends on Maxine |
| TOPOS (`topos`) | VAE/DiT weights need a manual download that we have not done |

**Reading the results:** MapAnything + GNM has the lowest nose error (about 24 % below the plain HRN fit), because its multi-view point maps constrain the nose profile. HRN Head has the best overall landmark error and is the fast fallback. VGGTFace and VGGT + GNM match the face outline best.

---

## Millimetre scale and measurements

- **Scale:** photos carry no absolute size. Each head is scaled so the distance between the pupils is **63 mm** (adult average). Absolute sizes therefore carry about **±5 %** uncertainty. Relative changes from the sliders are exact in the model's own millimetres.
- **Own measurement:** if the subject's real pupil distance is known, enter it in the Export panel (`custom_ipd_mm`). The meshes, measurements and `changes.json` are rescaled to it.
- **Checking the sliders:** each tool has a smooth weight mask that is 1 at the centre of its nose region and fades to 0 at the edge. At the centre, a slider at *N* mm moves the surface by exactly *N* mm. Width tools are a total width change, so each side moves *N*/2. The **maximum displacement** measurement and the mm heatmap show what actually moved, so the value can be checked on screen. `measurements.json` records each measurement before and after the change.

---

## Speed and hardware

| | |
|---|---|
| Where it runs | Our own computer, fully local (no cloud, no internet needed after setup) |
| GPU | NVIDIA GeForce RTX 5060 Laptop, 8 GB VRAM (Blackwell `sm_120`, driver 580.196.07) |
| CPU / RAM | Intel Core i7-13700HX / 32 GB |
| PyTorch | 2.11 with CUDA 12.8 (`cu128`) locally; the Docker image runs the same code on CUDA 13.0 |
| **Person 1 time** (photo upload → editable model on screen, from screen recording) | **[0:00]** |
| Typical job time | 36–59 s per workflow (table above); about 65 s for a video-only job with `mediapipe_mv_fusion` |
| Slowest step | Full-head fit (multi-view optimisation, step 4) |

Memory handling: `bfloat16` autocast, `torch.inference_mode()`, one model loaded at a time, and explicit VRAM cleanup between models so every workflow fits in 8 GB.

---

## Capture guide

**Photos (3–5):** front, about ±45°, and about ±90°. Add one from below if nostril detail matters.

**Video (5–10 s, works on its own):**
1. Start looking straight at the camera.
2. Slowly turn the head at least 45° to one side, then to the other.
3. Keep the eyes open and the mouth closed.
4. Don't circle all the way round. MediaPipe loses the face beyond about ±60°, so frames of the back of the head are skipped.

**For both:**
- Use even light, a plain background, and the same neutral expression throughout.
- Remove glasses, lanyards, necklaces and scarves, and tie back hair that covers the ears.
- Hold the phone at arm's length. Close-up selfies distort the nose.

---

## Setup & Quick Start

```bash
# 1. Run automated setup (creates .venv, installs PyTorch cu128, backend & frontend deps)
./scripts/setup.sh

# 2. Verify hardware, local models, and workflow readiness
.venv/bin/python scripts/verify_models.py

# 3. Optional: auto-download small assets (e.g. MediaPipe Face Landmarker ~3.6 MB)
.venv/bin/python scripts/download_models.py --all-small

# 4. Start FastAPI backend (Terminal 1)
.venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000

# 5. Start React + Three.js frontend (Terminal 2)
cd frontend && npm run dev
```

Open `http://127.0.0.1:5173`. Large research checkpoints are not downloaded automatically. `verify_models.py` lists each missing file with its download page; place it under `MODEL_ROOT` at the path it prints. The built-in `mediapipe_mv_fusion` workflow needs only the small MediaPipe asset.

### Docker Compose Quick Start (NVIDIA GPU Default)

```bash
# Build and start GPU-enabled backend (CUDA 13.0 + Blackwell sm_120) + Nginx frontend
docker compose up --build -d

# Run backend tests inside the running container
docker compose exec backend pytest -v
```

The stack mounts `./models` (or `HOST_MODELS_DIR`) to `/models` and binds your local PyTorch CUDA 13.0 runtime (`HOST_TORCH_SITE`) read-only into `/opt/torch_cu130`. The frontend waits for the backend healthcheck to confirm `cuda:0` is active before starting.

Open `http://127.0.0.1:5173` (Nginx serves the React/Three.js bundle and proxies `/api/*` + SSE streams to port `8000`).

> **Note on `/models` directory**: Configured in `.env` as `MODEL_ROOT=/models`. If `/models` is not writable on your workstation, `backend/config.py` automatically falls back to `./models` and surfaces the command `sudo mkdir -p /models && sudo chown $USER:$USER /models` in `/api/health` and the Model Manager UI.

### Main settings (`.env`)

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_ROOT` | `/models` | Where model checkpoints live |
| `MAX_INPUT_IMAGES` | `16` | Most views (photos + video frames) used per job |
| `VIDEO_SAMPLE_FPS` | `10` | Video frames analysed per second (the sharpest frame in each window is used) |

See `.env.example` for the full list.

---

## Using the app

1. **Upload:** add photos, a head-turn video, or both. Each file is checked for blur, brightness, face size and head angle, with messages in Turkish or English. **Try Sample 3D Head** opens the studio without any upload.
2. **Choose a workflow:** pick a workflow card. The UI pre-selects the built-in `mediapipe_mv_fusion`, which needs no large checkpoints; for the best nose accuracy choose **MapAnything + GNM Head**. **Settings** on a card opens that model's parameters.
3. **Reconstruct:** progress is streamed live (input check → video frames → model check → 3D reconstruction → head alignment → texture → nose masks → GLB export).
4. **Edit the nose:** move the sliders; the camera turns to the most useful view. Compare with before/after, wipe, ghost or heatmap modes.
5. **Export** the files, and **delete** the personal data when finished.

### Per-model settings

Each workflow card has a **Settings** button that opens that model's tunable parameters:
- **Shared full-head parameters**, used by every model: model-geometry strength, detail-refinement steps, hair-volume steps, and on/off switches.
- **Model-specific parameters**: point-map confidence cutoff, GNM fitting iterations, VGGTFace visibility cutoff and RealDenseFace confidence cutoff.

Changed values are saved per model in the browser and sent with the next reconstruction. The values a job used are recorded in its `metadata.json` under `settings`.

Parameters are declared once in `backend/reconstruction/workflow_settings.py`, with type, range, default and EN/TR help text. The API validates every request against that file: unknown parameters are rejected with HTTP 422 and out-of-range values are clamped. To add a parameter, declare it there and read it from the adapter's `options` (scope `model`) or the `geometry` config (scope `geometry`). The defaults are the benchmarked values.

---

## API

FastAPI on port 8000; interactive docs at `http://127.0.0.1:8000/docs`.

| Method & path | Purpose |
|---|---|
| `GET /api/health` | GPU, model root and readiness |
| `GET /api/models`, `GET /api/models/{id}/status`, `POST /api/models/{id}/download` | Model status and downloads |
| `GET /api/workflows` | Workflows with readiness |
| `POST /api/uploads` | Upload photos (`front`, `right_45`, …, `photos[]`) and/or `video`; returns validation |
| `POST /api/uploads/validate`, `DELETE /api/uploads/{upload_id}` | Re-validate or delete an upload session |
| `POST /api/reconstruct` | Start a job (`upload_id`, `workflow_id`, `texture_resolution`, `settings`) |
| `POST /api/demo/sample` | Sample head without uploads |
| `GET /api/jobs/{job_id}`, `GET /api/jobs/{job_id}/progress` (SSE), `POST /api/jobs/{job_id}/cancel` | Job status, live progress, cancel |
| `GET /api/jobs/{job_id}/mesh`, `/weights`, `/texture`, `/observed-mask`, `/metadata` | Result data for the viewer |
| `POST /api/export/{job_id}` | Export with slider `changes` and optional `custom_ipd_mm` |
| `DELETE /api/jobs/{job_id}` | Permanently delete a job and its personal data |

---

## Model License & Commercial-Use Declarations

No model was trained by us; all are used with their published pre-trained weights. Models marked **No** must not be used commercially without a licence from their provider.

| Model / Component | Provider | Used for | License | Commercial Use |
|---|---|---|---|---:|
| **MediaPipe Face Landmarker** | Google | Landmarks, head pose, video frame scoring | Apache-2.0 | Yes |
| **FaRL / Facer** | FacePerceiver | Face parsing (skin, hair, ears) | MIT | Yes |
| **HRN / HRN Head** | Alibaba | Full-head 3DMM (every workflow), `hrn_head` | Apache-2.0 (code) / research weights | Weights restricted |
| **MV-HRN** | Alibaba | `mv_hrn` | Apache-2.0 (code) / research weights | Weights restricted |
| **GNM Head** | Google | `*_gnm` workflows | Apache-2.0 / Google GNM License | Yes |
| **MapAnything** | Meta | `mapanything_gnm` | Apache-2.0 | Yes |
| **Depth Anything 3** | ByteDance | `da3_pixel3dmm` | Apache-2.0 | Yes |
| **VGGT-1B** | Meta | `vggt_gnm`, UVFaceFusion, VGGTFace | VGGT Non-Commercial (commercial weights: `facebook/VGGT-1B-Commercial`) | Variant required |
| **VGGT-Omega** | Meta | `omega_pixel3dmm` | Meta Research License | No |
| **DVLT (Déjà View)** | NVIDIA | `dvlt_*` workflows | NVIDIA Non-Commercial Source Code License | No |
| **Pixel3DMM** | TUM | `*_pixel3dmm`, UVFaceFusion, VGGTFace | TUM Non-Commercial Research License | No |
| **UVFaceFusion** | Tsinghua | `uvfacefusion` | Tsinghua Academic / Research License | No |
| **VGGTFace** | Tsinghua | `vggtface` | Tsinghua Academic / Research License | No |
| **RealDenseFace** | Research collaborators | `flame_realdenseface` | MIT / research weights | Weights restricted |
| **FLAME 2023 Open** | Max Planck Institute | FLAME topology for FLAME workflows | CC-BY-4.0 (geometry); texture data CC BY-NC-SA | Geometry yes / textures no |
| **nvdiffrast** (library) | NVIDIA | Exact visibility and silhouettes | NVIDIA Source Code License (non-commercial) | No (a software fallback works without it) |
| **InsightFace AntelopeV2** | InsightFace | Installed with Pixel3DMM's preprocessing tools | Non-commercial research (weights) | No |
| **MICA** | Max Planck Institute | Downloaded; not used by any workflow | Non-commercial research | No |
| **TOPOS** | Alibaba | `topos` (not working: weights missing) | MIT | Yes |
| **NVIDIA Maxine AR SDK** | NVIDIA | `maxine`, `dvlt_maxine` (not working on this GPU) | NVIDIA Maxine SDK EULA | Per EULA |

---

## Limitations

- **Back of the head, behind the ears, and hair** are estimated from the statistical head model unless photographed. Hair is a colour layer, not strands.
- **Ears and neck** use the subject's skin tone but not photographed detail (moles, piercings).
- **Absolute scale** comes from a 63 mm average pupil distance (about ±5 %) unless the real value is entered.
- **Full profiles (about 90°):** MediaPipe often fails on them, so those photos or video frames are dropped. Video frames beyond about ±60° are not used.
- **One photo only:** works, but the nose projection is mostly estimated.
- **Maxine and TOPOS** don't run on this setup (see [Workflows](#workflows)).
- **The benchmark has only two volunteers.** The ranking is a guide, not proof.

---

## Project Structure & Testing

- `configs/`: `models.yaml` (checkpoints and licences), `workflows.yaml`, `reconstruction.yaml` (preprocessing, geometry, texture), `deformation.yaml` (the 12 nose tools)
- `backend/`:
  - `api/`: FastAPI routes
  - `preprocessing/`: image checks, landmarks, pose, video frame selection
  - `reconstruction/`: job manager, 15 model adapters, 7 hybrid workflows, shared full-head stage
  - `geometry/`, `texture/`, `deformation/`, `exporters/`: shared engines
- `frontend/`: React + TypeScript + Tailwind CSS + Three.js (`@react-three/fiber`, `@react-three/drei`) + Zustand
- `scripts/`:
  - `setup.sh`: environment setup
  - `download_models.py`: model downloads
  - `verify_models.py`: model and workflow readiness
  - `benchmark.py`: benchmark runner (`--subject-dir --workflow`)
  - `build_nvdiffrast.sh`: nvdiffrast build for `sm_120`
- `docs/full_head_reconstruction.md`: technical report covering root causes, method, benchmark and limitations
- `tests/`: unit and end-to-end tests (`.venv/bin/pytest -v`)

---

## Personal Data Protection

- **Storage:** volunteer photos, videos, extracted frames and reconstructed meshes stay on this computer only, in `workspace/uploads/`, `workspace/jobs/` and `workspace/outputs/` (gitignored). Nothing is uploaded to a cloud service.
- **Deletion:** the **Delete Personal Data & Outputs** button in the Export panel, or `DELETE /api/jobs/{job_id}`, permanently erases a job's media and outputs. `DELETE /api/uploads/{upload_id}` erases an upload session.
- **After the event:** all volunteer data will be deleted this way.
- **Comparison boards:** benchmark comparison boards under `workspace/dev/bench/` contain volunteer images. They are gitignored and not shared outside the team.

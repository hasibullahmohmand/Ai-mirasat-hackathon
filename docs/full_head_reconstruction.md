# Full-Head Reconstruction & Texture Fusion — Technical Report

This document explains why earlier reconstructions had poor ears, sides, backs of head and distorted eyes/lips. It covers how commercial and open-source systems solve the same problem, what we changed, and what each change does and does not fix.

---

## 1. Root causes of the reported problems

| Symptom | Root cause found in the code |
|---|---|
| Single-image HRN: unrealistic ears, sides, back of head | HRN's face model (BFM, 35,709 vertices) only covers the face. The head was completed by stitching a generic template onto the face boundary, so the ears and skull belonged to nobody in particular. |
| Poor face → head texture transition | Texture outside the face was a fixed template with no colour matching, and it was hard-cut at the face boundary (no feathering or multiband blend). |
| White ears, shirt or lanyard in the texture | Texture sampling had no semantic gate, so every pixel that projected onto the mesh was used. That included background, clothing and hair seen past the silhouette. |
| Multi-image: distorted eyes and lips | 1. Views were fused with one shared expression, but people blink and move their mouth between photos. 2. All views were averaged with only a cosine weight, so small misalignments ghosted thin structures such as eyelids and lip edges. 3. Visibility came from a splat z-buffer, not true occlusion. |
| All model workflows looked nearly the same | `finalize_mesh_result` discarded each model's own geometry after alignment. Only the landmarks reached the final mesh, so model differences disappeared. |
| Wrong nose measurements (e.g. 46.7 mm alar width) | Nasal anchors were taken from MediaPipe indices that sit on the cheek or the alar groove. They were not taken from the anatomical keypoints of the fitted model. |
| Later jobs silently worse after a MapAnything / VGGT-Omega / DA3 job | MapAnything enables TF32 matmuls **process-wide at import**. The fitter's projections (mm coordinates, ~3k px focal) and nearest-neighbour search lost precision, so the dense-landmark loss was **4× worse** (0.0267 vs 0.0068) for every later job on the server. The full-head stage now forces exact FP32 and restores the caller's setting afterwards (`full_fp32_precision`, covered by `tests/test_full_head_precision.py`). |
| Inconsistent FaRL parsing | The 512-px output was read as if it were 448 px, and the labels were mis-indexed. The result was a shifted mask. |

## 2. How others do it

### Commercial / closed-source

| System | Approach relevant to us |
|---|---|
| **Crisalix (3D aesthetic simulation)** | Uses 3 photos (front and two oblique) or a scan. It fits a statistical head to landmarks and silhouettes, then projects the photos onto a fixed-topology mesh. Unseen regions come from a parametric prior. Same idea as ours. |
| **Canfield Vectra** | Calibrated multi-camera stereo hardware, giving measured geometry everywhere it can see. That is not possible from phone photos, but it sets the accuracy target for the face (sub-mm). |
| **FaceGen** | Fits a PCA head (shape and colour) to 1–3 photos. Unseen texture is synthesised from a statistical colour model, colour-matched to the photo. |
| **Avatar SDK / itSeez3D** | Neural regression of a full-head mesh plus texture completion. Hair is a separate layer. |
| **Epic MetaHuman (Mesh to MetaHuman)** | Wraps a fixed-topology template onto a scan, then refines it with per-vertex offsets. Its "identity + offsets on fixed topology" pattern is the one we copied. |
| **Apple ARKit / Face ID** | Depth sensor plus a fixed-topology face mesh. Face only, with no ears or back of head. |
| **NVIDIA Maxine** | Per-frame face mesh fitting (landmarks and expression). Face only, and SDK-only on supported GPUs (not available on our hardware). |

### Open-source / research

| Method | Idea we reuse |
|---|---|
| **HRN / HRN-head (Alibaba, CVPR'23)** | A full-head 3DMM (37,550 vertices: BFM face plus ears, skull and neck) with an identity and expression basis. Gives a **full anatomical head on a fixed topology**. |
| **Deep3DFaceRecon, DECA/EMOCA, MICA** | Analysis-by-synthesis: optimise 3DMM coefficients against landmarks, silhouettes and photometric loss through a differentiable renderer. |
| **Pixel3DMM + FLAME, VHAP** | Dense per-pixel correspondences (UV or normal maps) as fitting targets. Better nose and cheek fidelity than sparse landmarks. |
| **Waechter et al. "Let there be color"** | Choose one best view per region instead of averaging, to avoid ghosting. Uses global colour adjustment for seams. |
| **AliceVision / Meshroom** | Multiband (Laplacian-pyramid) texture blending: low frequencies blend widely and high frequencies come from the best view. |
| **FFHQ-UV, UV-GAN, OSTeC** | Complete unseen UV regions with a learned or statistical prior, colour-transferred to the observed skin. |
| **VGGT, VGGT-Omega, MapAnything, DA3, DVLT** | Feed-forward multi-view point maps and cameras. Used as **geometric evidence**, not as the final mesh. |
| **GNM, UVFaceFusion, VGGTFace, RealDenseFace** | Face-specific reconstructors whose shape is used as evidence for the face region. |

**Common pattern among all high-quality systems**, which we adopted:

1. Fit a **fixed-topology full-head parametric model** to photo evidence.
2. Add **regularised per-vertex offsets** for details the basis cannot express.
3. Build the texture by **visibility-aware, semantic-gated best-view fusion with multiband blending**.
4. **Complete unseen regions from a prior** with colour transfer.
5. **Track which texels and vertices were observed and which were estimated.**

## 3. What we implemented

The new stage runs after **every** workflow (`backend/reconstruction/full_head.py`, enabled by `geometry.full_head_completion`). Each workflow's own model output is kept as evidence that steers the fit. All workflows end on the same 37k-vertex head topology, which keeps the nose deformation tools and GLB export identical. The only difference between workflows is how much their geometry drives the shape.

### 3.1 HRN full-head 3DMM (`backend/geometry/hrn_head_model.py`)
- **Problem:** template ears, skull and neck that belong to nobody.
- **How:** loads `ourRefineBFMEye0504_model.mat` (37,550 vertices, 80 identity and 64 expression components, converted to mm), the UV layout with split seams, the 68 anatomical keypoints and the hair mask.
- **Impact:** ears, skull and neck now come from the same identity coefficients as the face. Their proportions are correlated with the fitted face, not pasted on.
- **Limits:** ear detail is limited by the PCA basis. The back of the head is a statistical estimate.

### 3.2 Face parsing (FaRL, `backend/preprocessing/face_parsing.py`)
- **Problem:** wrong labels and offset masks contaminated the texture and the fitting.
- **How:** CelebAMask-HQ FaRL with 19 labels on a 1.9× head crop. Probabilities are warped back to full resolution with the correct 512/448 scale.
- **Impact:** gives per-pixel skin, ear, hair, eye and lip labels. These are used for texture gating, the silhouette loss and the evidence filter.

### 3.3 Multi-view analysis-by-synthesis fitting (`backend/geometry/head_fitting.py`)
- **Problem:** a single regressed shape does not agree with all photos. Expression differences between photos distort the eyes and lips.
- **How:** in PyTorch, one **shared identity** and focal length, with **per-view expression and pose**. Staged optimisation:
  1. pose
  2. 68 anatomical landmarks
  3. dense MediaPipe correspondences, plus face and nose contour distance transforms, plus an **nvdiffrast silhouette (soft-dice) loss**
  4. alignment to model evidence and an evidence fit
  5. Laplacian-regularised per-vertex offsets
  6. hair volume fitted to the hair silhouette (scalp normal offsets, clamped to 0–40 mm).
  7. Cheek and jaw contours refined against the photos, with camera pose and central facial features fixed.
- The contour pass fits the cheek and jaw outline separately from the chin. A chin-width estimate needs an exposed skin boundary that agrees with the jaw landmarks. The fitter skips that estimate when the chin is covered or the view is too oblique. A proposed fit must improve overall without materially degrading either visible contour.
- Full-head workflows default to the photo-based fit. **Cheek and jaw narrowing** is an optional manual taper and defaults to 0%.
- **Model used:** HRN-net coefficients for initialisation, the HRN head basis, MediaPipe and FaRL for targets, and each workflow's model (VGGT, DA3, Pixel3DMM, …) as evidence.
- **Impact on subject A:** the silhouette dice loss drops from 0.158 to 0.047 after offsets. The hair stage reaches dice 0.078 with 5.9 mm mean volume. The landmark loss drops 2.6× in the offsets stage.
- **Limits:** the 90° profile view fails MediaPipe for one subject and is dropped. Metric scale comes from a 63 mm IPD prior, not a measurement.

### 3.4 Model evidence (`evidence_from_result`, `HeadFitter`)
- **Problem 1:** all workflows produced the same face because the model geometry was discarded.
- **Problem 2:** once the geometry was used, point-map workflows (VGGTFace, DVLT, VGGT, VGGT-Omega) produced **wider, flatter faces**. Jaw-width ÷ face-height was 5–11 % larger and depth ÷ height was lower than in the photo-driven workflows. Two causes:
  - Feed-forward models are least accurate in depth, so their faces come out flattened or stretched along the camera ray. A uniform-scale alignment can't absorb that.
  - The evidence was fitted by re-optimising the 3DMM **identity**, whose statistical modes couple depth and width ("fuller face" moves the cheeks forward *and* outward). A depth correction therefore leaked into width.
- **How (general, the same for every model):** "photos determine what the camera sees in the image plane; 3D models only add depth".
  1. `finalize_mesh_result` keeps the model's `raw_geometry`, and hybrid workflows pass their backbone point maps through.
  2. Skin-labelled, eroded, confidence-weighted points are aligned with a similarity transform (Umeyama on landmarks), **plus a separate depth scale along the frontal camera's viewing axis**. This absorbs each model's depth calibration error (estimated at 0.92 for VGGT on subject A, for example).
  3. The fit uses a **point-to-plane residual weighted by how much the surface faces the camera**. Side-facing surfaces, which decide width, get zero weight.
  4. The evidence may only move face vertices through a **smooth per-vertex displacement along the frontal viewing ray**. Identity coefficients are fitted to the photos only, and all later stages are photo-driven.
- **Impact (VGGT + GNM, subject A):**
  - cheek ÷ height 1.298 → 1.261 (the FLAME workflow gives 1.263)
  - jaw ÷ height 1.124 → 1.101
  - depth ÷ height 1.010 → 1.058
  - the silhouette loss no longer rises during the evidence stage
- **Limits:** evidence can't correct a wrong width from the photos; it can only refine depth. With a single frontal photo, depth still comes mostly from the statistical prior plus the model's depth shape.

### 3.5 Texture fusion (`backend/texture/fusion.py`)
- **Problem:** ghosted eyes and lips, white ears and clothing, a hard face-to-head seam.
- **How:**
  1. Each view is projected with its **own fitted expression**, so the eyes and lips line up per photo.
  2. **Exact nvdiffrast depth visibility** with a 1.5 mm tolerance.
  3. **Semantic gating** rejects background, cloth, hat, glasses, hair-over-skin and neck straps.
  4. View weights are cos^2.5 × resolution × border feather. Weights are sharpened to the power 4 (close to best-view selection).
  5. The eyes, brows and lips prefer the frontal view. The nose selects samples by local view quality.
  6. Per-view gain matching.
  7. **Burt–Adelson multiband blending.**
  8. Pull-push hole filling.
  9. The HRN template is **LAB colour-transferred** to the observed skin for unseen texels, with distance-transform feathering at the boundary.
  10. A separate hair colour layer.
- **Grazing views and occlusion edges** (added after spots appeared on the ears and neck in every workflow):
  - A view that sees a surface almost edge-on stretches one pixel over a long strip. Such samples are now dropped for head, ear and neck texels when the camera looks at the surface more than ~70° from straight on (cos < 0.3, ramping to full weight at cos 0.55). Face texels keep a lenient cutoff (cos 0.15 → 0.35), because nose sidewalls are often only seen obliquely and a template face looks artificial.
  - Samples within 0.6 % of the image size of a depth discontinuity (jaw over neck, ear over head, silhouette) are dropped, following Waechter et al. 2014. They are taken from another view or filled from the colour-matched template.
  - Effect: the black spot under the ear and the dark streak from the earlobe down the neck are gone. The photographed share of the texture falls by about 4 points (41.7 → 38.0 % on subject A, 33.2 → 29.4 % on subject B), because those texels are now honestly marked as estimated.
- **Neck uses tone only, never photo detail** (added because lines remained on the neck: the beard's lower edge landing mid-neck, a U-shaped collar band, and vertical edge lines):
  - The neck is poorly observed (shadow under the jaw, collar, straps) and its geometry is loosely constrained, so any photo edge projected onto it lands in the wrong place.
  - Head-part vertices below the subject's own fitted jaw angle (gonion, iBUG 4/12) are labelled neck (region 3). Their photo weight is zero.
  - The neck is filled from the template, colour-matched to the subject's clean cheek tone: the upper cheek in front of the ear, with the darkest 15 % and brightest 5 % trimmed. The same tone is used for the head, neck and ears, so no colour boundary forms near the ear. An earlier version measured the tone over all face skin (beard included) and shifted the neck toward its shadowed photo tone; both made the neck darker and greyer than the ear. The edge is feathered into the photographed jaw.
  - The face, jaw and beard texture are unchanged. The neck is reported as estimated.
  - Effect: on both subjects the neck lines are gone and the jaw and beard are identical to before. The photographed share falls to 26.2 % (A) and 19.6 % (B), because the neck now counts as estimated.
- **Lower-face texture** rejects projections near the parsed skin-to-hair and skin-to-neck edges and prefers a better-lit view where cameras disagree. For the narrow band along the jaw outline, smooth cast shadows are lifted toward nearby photographed skin. Strong dark evidence on the photographed front of the chin disables that lift so it preserves facial hair. Unobserved jaw and neck use the subject's skin tone.
- **Ears use the face's tone, never photo detail** (added because ears showed a red rim and dark "tears" inside the ear bowl):
  - There were three sources:
    - The HRN template texture has a real ear photograph baked in (dark concha shadow, red helix rim).
    - The fitted ear shape comes from the statistical model, not from the photos, so photo folds, hair and shadows land misaligned.
    - The HRN UV layout overlaps about 830 ear triangles.
  - Ears (region 4) are a fixed vertex set of the HRN topology (1,186 vertices), selected once on the mean shape relative to the jaw-line keypoints, so the set is identical for every subject. Their photo weight is zero.
  - **Colour:** the subject's own upper cheek just in front of the ear (between eye and nose-tip height, so beard and sideburns are mostly excluded; darkest 15 % and brightest 5 % trimmed).
  - **Variation:** only the template's gentle variation (L ±8, a/b ±4, softened). It is never amplified: rescaling it to a bearded cheek's detail level turned stubble into red-brown blotches, a version that was rejected.
  - **Shading:** soft ambient-occlusion shading of the folds (L × (1 − 0.15·occ)). Ambient occlusion is rendered with nvdiffrast from 96 directions in about 0.4 s.
- **Nose texture** uses a continuous UV chart cut from the fixed HRN template. It gives the tip, sides and nostril rims their own space in the atlas. The chart reuses the positions of the original mesh vertices, and seam normals are smoothed in the viewer and exported meshes.
  - For each nose texel, the fusion code tests visibility, viewing angle, projected resolution, sharpness of the nose crop and the semantic label. Underside samples need a clear projection inside the parsed nose from below. Weak samples can leave a texel uncovered even in a single-photo reconstruction.
  - Gaps inherit skin color and fine variation first from nearby photographed nose skin and then from the upper cheek. The fitted surface supplies cavity shading, and completed texels are marked as estimated. The chart border fades into the adjacent skin.
- **UV layout repair** (`plan_uv_repair`, `paint_repaired_cells`):
  - Outside the nose chart, triangles whose UV footprint is collapsed (< 10 % of the median texel density) or overdrawn by other triangles (< 30 % of their texels) get their own 16-px cell in unused atlas space.
  - The cells' corners become new vertices appended at the end, so existing vertex and landmark indices are unchanged.
  - Cells are painted after fusion from smooth per-vertex colours. Painting them during fusion produced a mosaic, because fusion filters in atlas space and mixes neighbouring cells.
  - Open vertices keep their neighbours' colour; enclosed ones blend to the region's tone with cavity shading, so the colour is continuous at the region border.
  - Ear overlaps are left alone, because every ear triangle receives the same synthesised skin.
  - Islands are edge-padded by 4 texels.
  - The viewer averages normals across vertices that share a position (UV seams and repaired triangles), so duplicates never shade as facets.
- The HRN mesh can still give shallow nostrils when the photographs provide limited shape evidence. The atlas change preserves the fitted nasal shape.
- **Impact:** sharp eyes and lips, natural skin colour continuity onto the ears and neck, and no clothing on the skin.
- **Limits:** the texture behind the ears and the back of the head is estimated unless a rear view is supplied. The neck and ears carry the subject's skin tone but not their photographed detail (moles, piercings, tattoos). Hair is a flat colour layer, not strands.

### 3.6 Observed vs estimated
Every result carries `observed_mask` (per texel) and `full_head_report.texture_observed_ratio`.
- **Photographed** means a texel was seen in at least one photo and passed the visibility and semantic checks.
- **Estimated** means it was completed from the prior: usually the back of the head, behind the ears, under the chin, and the hair volume.
- The front end can show this mask, so clinicians know which parts are measured.

### 3.7 nvdiffrast (differentiable rasterizer)
nvdiffrast is a library, not a model. It provides exact visibility and differentiable silhouettes. We build it for sm_120 (Blackwell) with the CUDA 13.0 pip toolchain (`scripts/build_nvdiffrast.sh`). The wheel is cached in `/models/cache/wheels` and installed by the container entrypoint. If it is unavailable, the code falls back to a software z-buffer and skips the dice loss.

## 4. Per-model role

| Workflow | What the model contributes as evidence |
|---|---|
| `hrn_head` | Single/per-view HRN reconstruction: its face mesh (`raw_geometry`) plus HRN coefficients for initialisation |
| `mv_hrn` | Joint multi-view HRN face mesh |
| `mediapipe_mv_fusion` | Built-in multi-view landmark/silhouette face reconstruction |
| `pixel3dmm_flame` | FLAME face fitted to Pixel3DMM dense UV + normal predictions |
| `flame_realdenseface` | FLAME face fitted to RealDenseFace dense UV correspondences + relative depth |
| `uvfacefusion`, `vggtface` | Face mesh from the Tsinghua multi-view regressors |
| `vggt_gnm`, `dvlt_gnm`, `mapanything_gnm` | Backbone multi-view point maps (skin-masked, confidence-weighted) + GNM head fit |
| `omega_pixel3dmm`, `da3_pixel3dmm`, `dvlt_pixel3dmm` | Backbone point maps / depth + Pixel3DMM face fit |

## 5. Benchmark

### 5.1 Protocol
- **Held-out photo test.** One photo is removed. The head is reconstructed from the remaining photos, then rigidly posed (PnP) onto the removed photo and scored there. No setting was tuned on these scores.
  - **Subject A:** reconstructed from 2 photos (frontal and right oblique). Scored on the unseen 41° oblique.
  - **Subject B:** reconstructed from **one frontal photo** (the 90° profile is unusable because MediaPipe fails on it). Scored on the unseen −40° oblique. This is the single-image case from the original HRN complaint.
- **Metrics**, normalised by the distance between the outer eye corners:
  - **Stable NME:** mean landmark error over brows, nose and eye corners. Lower is better.
  - **Nose NME:** the same over the 9 nose landmarks. Lower is better.
  - **Face IoU:** silhouette overlap with FaRL's skin mask, with hair ignored. Higher is better.
- **Jaw contour NME is collected but not used for ranking.** On an oblique photo the jaw outline is a self-occluding silhouette, and MediaPipe places those points inconsistently. Every method scores 0.15–0.28 on it.
- **Every workflow runs in its own process**, so one model's global state can't affect another (see the TF32 issue in §1).

### 5.2 Held-out results (sorted by nose error, the jury's focus)

| Workflow | Stable NME A / B / **mean** ↓ | Nose NME A / B / **mean** ↓ | Face IoU A / B / **mean** ↑ | Time (s) |
|---|---|---|---|---:|
| `mapanything_gnm` | 0.0311 / 0.0351 / 0.0331 | 0.0232 / 0.0314 / **0.0273** | 0.929 / 0.903 / 0.9162 | 53 |
| `da3_pixel3dmm` | 0.0411 / 0.0383 / 0.0397 | 0.0279 / 0.0381 / 0.0330 | 0.931 / 0.903 / 0.9173 | 42 |
| `pixel3dmm_flame` | 0.0343 / 0.0372 / 0.0357 | 0.0361 / 0.0354 / 0.0358 | 0.924 / 0.904 / 0.9143 | 36 |
| `mediapipe_mv_fusion` | 0.0345 / 0.0377 / 0.0361 | 0.0359 / 0.0359 / 0.0359 | 0.925 / 0.905 / 0.9151 | 36 |
| `hrn_head` | 0.0304 / 0.0336 / **0.0320** | 0.0401 / 0.0318 / 0.0359 | 0.899 / 0.896 / 0.8977 | 37 |
| `uvfacefusion` | 0.0348 / 0.0370 / 0.0359 | 0.0384 / 0.0354 / 0.0369 | 0.929 / 0.911 / 0.9198 | 59 |
| `dvlt_gnm` | 0.0352 / 0.0466 / 0.0409 | 0.0296 / 0.0460 / 0.0378 | 0.910 / 0.928 / 0.9192 | 40 |
| `dvlt_pixel3dmm` | 0.0360 / 0.0477 / 0.0418 | 0.0303 / 0.0473 / 0.0388 | 0.907 / 0.925 / 0.9158 | 42 |
| `vggtface` | 0.0357 / 0.0389 / 0.0373 | 0.0407 / 0.0378 / 0.0393 | 0.940 / 0.929 / **0.9349** | 56 |
| `vggt_gnm` | 0.0356 / 0.0393 / 0.0374 | 0.0391 / 0.0396 / 0.0394 | 0.938 / 0.932 / 0.9347 | 49 |
| `mv_hrn` | 0.0313 / 0.0356 / 0.0335 | 0.0392 / 0.0399 / 0.0396 | 0.928 / 0.933 / 0.9308 | 38 |
| `omega_pixel3dmm` | 0.0327 / 0.0381 / 0.0354 | 0.0417 / 0.0377 / 0.0397 | 0.914 / 0.922 / 0.9181 | 57 |
| `flame_realdenseface` | 0.0387 / 0.0403 / 0.0395 | 0.0570 / 0.0448 / 0.0509 | 0.828 / 0.891 / 0.8593 | 40 |

### 5.3 Reading the results
- **Best nose accuracy: `mapanything_gnm`.** It has the lowest nose error on both subjects (mean 0.027 vs 0.036 for the plain HRN fit, about 25 % lower) and the second-best stable-landmark error. The multi-view point maps constrain the nose profile, which photo landmarks alone do not.
- **Best overall landmarks: `hrn_head`**, with the lowest stable NME. Its face silhouette is the weakest (IoU 0.898), so its cheek and jaw width are less accurate.
- **Best silhouette: `vggtface` and `vggt_gnm`** (IoU ≈ 0.935). They have average nose error.
- **Weakest: `flame_realdenseface`**, worst on nose error (0.051) and IoU (0.859). Its dense UV predictions transferred poorly to these photos.
- **Recommended default for the demo: `mapanything_gnm`.** `hrn_head` is the fast fallback (about 37 s vs 53 s).
- **Single-image case (subject B):** every workflow completed. Nose errors are 0.031–0.048, so the ranking is less clear-cut than with 2 photos. That is expected, since a single frontal photo barely constrains nose projection.

### 5.4 How much to trust these numbers
- **Only 2 volunteers.** Differences under about 0.003 NME are within run-to-run noise. The ranking points to which workflows look strongest; it does not prove one is better. The hidden jury set is the real test.
- **No settings were tuned per subject or on the held-out scores.** Evidence weight, number of fitting steps and texture parameters are the same for every workflow and subject.
- **A rejected experiment:** a stronger lanyard/necklace filter removed only part of the cord on subject A and wrongly erased the beard's lower edge on subject B. It was reverted to avoid tuning rules to these two volunteers. The recommended fix is in the capture guideline below.

### 5.5 Capture guideline (generalises better than special-case code)
- Remove lanyards, necklaces, scarves and glasses. Tie back hair that covers the ears.
- Use 3–5 photos: frontal, about ±45° and about ±90°. Add a photo from below if nostril detail matters.
- Use even lighting, a plain background, a neutral expression and the same expression in every photo.
- Hold the phone at arm's length (about 26 mm equivalent focal length). Avoid close-up selfies, which distort the nose.

Visual comparison boards (front, ±45°, ±90°, bottom, back for every workflow) are generated locally under `workspace/dev/bench/BOARD_*_v3.jpg`. They contain volunteer images and are gitignored; don't share them outside the team.


## 6. Licences of the new components

| Component | Licence | Commercial |
|---|---|---|
| HRN head model and assets | Apache-2.0 (code/assets), research weights for HRN-net | Check weights |
| FaRL face parsing | MIT | Yes |
| MediaPipe | Apache-2.0 | Yes |
| nvdiffrast | NVIDIA Source Code License (non-commercial) | **No**: needs an NVIDIA licence for commercial use; the software fallback works without it |

## 7. Known limitations
- The back of the head, behind the ears, and the hair are **estimated**, unless rear or side photos are supplied.
- With a single frontal photo, the ears come from the statistical prior and are not observed.
- Metric scale comes from the average IPD (63 mm), so absolute sizes carry about ±5 % uncertainty. Relative nose edits in mm are consistent.
- The TOPOS VAE/DiT weights and FLAME 2023 need a manual download or registration. NVIDIA Maxine is not supported on this GPU.

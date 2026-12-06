"""Photo confidence, texture provenance, and geometric seams around the nose."""

import cv2
import numpy as np

from backend.geometry.mesh_validation import compute_vertex_normals
from backend.preprocessing.face_parsing import L
from backend.texture.fusion import UVRaster, _blend_nose_border, _complete_nose, fuse_texture, rasterize_uv


def _render_nose(images, parsings):
    vertices = np.array([[-22, -22, 320], [-22, 22, 320], [22, 22, 320], [22, -22, 320]], dtype=np.float32)
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    uvs = np.array([[0.2, 0.2], [0.2, 0.8], [0.8, 0.8], [0.8, 0.2]])
    size = 96
    raster = rasterize_uv(uvs, faces, size)
    occlusion = np.zeros((size, size), dtype=np.float32)
    occlusion[38:58, 62:70] = 0.8
    return fuse_texture(
        [vertices] * len(images), faces, uvs, images,
        [np.array([[1200, 0, 128], [0, 1200, 128], [0, 0, 1]])] * len(images),
        [np.eye(3)] * len(images), [np.zeros(3)] * len(images), parsings,
        np.full((size, size), 2, np.uint8),
        template=np.full((size, size, 3), 172, np.uint8), size=size, raster=raster,
        texel_occlusion=occlusion, nose_faces=np.array([True, True]),
    )


def _photo():
    y, x = np.mgrid[:256, :256]
    texture = 60 * ((x // 5 + y // 5) % 2)
    return (texture[..., None] + [143, 93, 66]).astype(np.uint8)


def test_nose_uses_sharp_nonfrontal_source_when_frontal_is_blurred():
    sharp = _photo()
    blurred = cv2.GaussianBlur(sharp, (0, 0), 10)
    skin = np.full(sharp.shape[:2], L["nose"], np.uint8)
    atlas = _render_nose([blurred, sharp], [skin, skin])
    assert atlas.observed[48, 48] == 255
    assert atlas.source_view[48, 48] == 1
    assert atlas.texture[26:42, 26:42, 0].std() > 10


def test_nose_single_view_fills_occluded_skin_and_preserves_cavity_shading():
    photo = _photo()
    parsing = np.full(photo.shape[:2], L["nose"], np.uint8)
    parsing[:, 150:] = L["eyeglasses"]
    atlas = _render_nose([photo], [parsing])
    assert atlas.observed[48, 32] == 255
    assert atlas.observed[48, 66] == 0 and atlas.source_view[48, 66] == -1
    assert atlas.texture[27:34, 62:70, 0].mean() > 130
    assert atlas.texture[45:51, 62:70, 0].mean() < 80


def test_missing_nose_inherits_cheek_and_limits_shading_to_the_cavity():
    observed = np.zeros((64, 64), dtype=bool)
    observed[4:20, 4:20] = True
    nose = np.zeros_like(observed)
    nose[30:60, 30:60] = True
    cavity = np.zeros((64, 64), dtype=np.float32)
    cavity[40:47, 40:47] = 1
    old = np.full((64, 64, 3), 128, dtype=np.float32)
    photo = np.full_like(old, [190, 145, 110])
    fused = old.copy()
    _complete_nose(fused, old, photo, observed, nose, np.ones_like(cavity), observed, cavity)
    np.testing.assert_allclose(fused[33, 33], photo[4, 4], atol=1e-4)
    assert fused[43, 43, 0] < 80
    assert not observed[nose].any()


def test_chart_border_matches_neighbour_and_tracks_estimated_pixels():
    size = 64
    nose = np.zeros((size, size), dtype=bool)
    nose[12:29, 32:49] = True
    adjacent = np.zeros_like(nose)
    adjacent[12:29, 5:13] = True
    yy, xx = np.nonzero(nose | adjacent)
    texels = nose[yy, xx]
    raster = UVRaster(yy, xx, texels.astype(int), np.empty((0, 3)), size)
    orig_uv = np.column_stack(((xx[texels] - 20 + 0.5) / size, 1.0 - (yy[texels] + 0.5) / size))
    fused = np.zeros((size, size, 3), dtype=np.float32)
    fused[nose] = [100, 70, 60]
    fused[adjacent] = [160, 120, 90]
    observed = nose.copy()
    dominant = np.where(nose, 0, -1)
    _blend_nose_border(fused, observed, dominant, raster, nose, texels, orig_uv)
    np.testing.assert_array_equal(fused[20, 32], fused[20, 12])
    np.testing.assert_array_equal(fused[20, 40], [100, 70, 60])
    assert not observed[20, 32] and dominant[20, 32] == -1


def test_export_normals_are_equal_across_duplicated_uv_seam_positions():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0], [1, 0, 0], [0, 0, 1]])
    faces = np.array([[0, 1, 2], [4, 3, 5]])
    normals = compute_vertex_normals(vertices, faces, weld_seams=True)
    np.testing.assert_array_equal(normals[[0, 1]], normals[[3, 4]])
    np.testing.assert_allclose(normals[0], [0, 2**-0.5, 2**-0.5])

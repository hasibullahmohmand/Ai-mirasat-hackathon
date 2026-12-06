import cv2
import numpy as np

from backend.preprocessing.face_parsing import L
from backend.texture.fusion import (
    _extend_jaw_beard,
    _exterior_distance,
    _prefer_lit_jaw_samples,
    _relight_jaw_shadow,
    fuse_texture,
)


def test_prefer_clear_view_without_lightening_consistently_dark_facial_hair():
    # Strong shadow in the first column, consistent facial hair in the second, and a weak bright sample in the third.
    layers = [np.repeat(np.array([[90, 52, 88]], np.float32)[..., None], 3, axis=2),
              np.repeat(np.array([[170, 55, 168]], np.float32)[..., None], 3, axis=2)]
    weights = [np.ones((1, 3), np.float32), np.array([[0.9, 0.9, 0.01]], np.float32)]
    _prefer_lit_jaw_samples(layers, weights, np.zeros(3, dtype=int), np.arange(3))
    assert weights[0][0, 0] < 0.1
    np.testing.assert_array_equal(weights[0][0, 1:], [1, 1])
    np.testing.assert_allclose(weights[1], [[0.9, 0.9, 0.01]])


def test_jaw_rejects_hair_and_neck_pixels_and_fills_gaps_with_skin():
    vertices = np.array([[-22, -22, 320], [-22, 22, 320], [22, 22, 320], [22, -22, 320]], dtype=np.float32)
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    uvs = np.array([[0.2, 0.2], [0.2, 0.8], [0.8, 0.8], [0.8, 0.2]])
    size = 96
    photo = np.full((256, 256, 3), [196, 146, 120], dtype=np.uint8)
    parsing = np.full(photo.shape[:2], L["face"], np.uint8)
    parsing[:, :90] = L["neck"]
    parsing[:, 171:] = L["hair"]
    photo[(parsing == L["hair"]) | (parsing == L["neck"])] = [26, 21, 18]
    photo[99:140, 107:149] = [69, 52, 42]  # Real beard pixels remain labeled as face skin.
    result = fuse_texture(
        [vertices], faces, uvs, [photo], [np.array([[1200, 0, 128], [0, 1200, 128], [0, 0, 1]])],
        [np.eye(3)], [np.zeros(3)], [parsing], np.full((size, size), 1, np.uint8),
        template=np.full((size, size, 3), 64, np.uint8), size=size,
        tone_zones={"jaw": np.ones((size, size), bool)},
    )
    for x in (25, 70):
        assert result.observed[62, x] == 0
        assert result.texture[62, x, 0] > 150
    assert result.observed[48, 48] == 255
    assert result.texture[48, 48, 0] < 110


def test_smooth_jaw_shadow_is_lifted_and_the_photographed_chin_blocks_relief_for_a_beard():
    skin = np.array([194, 144, 118], dtype=np.uint8)
    cheek_lightness = float(cv2.cvtColor(skin.reshape(1, 1, 3), cv2.COLOR_RGB2LAB)[0, 0, 0])
    old = np.empty((128, 128, 3), dtype=np.float32)
    old[:] = skin
    old[53:75, 20:108] -= 40
    band = np.zeros((128, 128), dtype=np.float32)
    band[53:75, 20:108] = 1
    observed = np.ones_like(band, dtype=bool)
    clean = band == 0
    chin = np.zeros_like(observed)
    chin[38:50, 56:72] = True

    clean_subject = old.copy()
    _relight_jaw_shadow(clean_subject, observed, band, clean, chin, cheek_lightness)
    assert clean_subject[64, 64, 0] > old[64, 64, 0] + 20
    np.testing.assert_array_equal(clean_subject[clean], old[clean])

    old[chin] = [59, 48, 40]
    bearded_subject = old.copy()
    _relight_jaw_shadow(bearded_subject, observed, band, clean, chin, cheek_lightness)
    np.testing.assert_array_equal(bearded_subject, old)


def test_exterior_distance_ignores_internal_holes_like_mouth_slit():
    observed = np.zeros((128, 128), dtype=bool)
    observed[20:108, 20:108] = True
    observed[62:66, 54:74] = False  # internal mouth slit hole
    dist = _exterior_distance(observed)
    assert dist[20, 64] <= 1.0
    assert dist[61, 64] > 35.0


def test_strong_jaw_rim_bleed_is_replaced_with_clean_skin_when_no_beard():
    skin = np.array([198, 148, 124], dtype=np.uint8)
    cheek_lightness = float(cv2.cvtColor(skin.reshape(1, 1, 3), cv2.COLOR_RGB2LAB)[0, 0, 0])
    img = np.empty((128, 128, 3), dtype=np.float32)
    img[:] = skin
    # Simulate a dark grey-brown beard-like rim band along the jaw edge.
    img[72:92, 20:108] = [92, 76, 68]
    band = np.zeros((128, 128), dtype=np.float32)
    band[72:92, 20:108] = 1.0
    observed = np.ones_like(band, dtype=bool)
    clean = band == 0
    chin = np.zeros_like(observed)
    chin[40:56, 52:76] = True

    _relight_jaw_shadow(img, observed, band, clean, chin, cheek_lightness)
    assert img[82, 64, 0] > 180
    assert abs(img[82, 64, 1] - skin[1]) < 15
    np.testing.assert_array_equal(img[clean], np.broadcast_to(skin.astype(np.float32), img.shape)[clean])


def test_extend_jaw_beard_mirrors_dark_beard_outward_and_skips_bare_skin_edges():
    skin = np.array([196, 146, 122], dtype=np.uint8)
    beard = np.array([58, 48, 42], dtype=np.uint8)
    cheek_lightness = float(cv2.cvtColor(skin.reshape(1, 1, 3), cv2.COLOR_RGB2LAB)[0, 0, 0])
    img = np.empty((192, 192, 3), dtype=np.float32)
    img[:] = skin
    observed = np.zeros((192, 192), dtype=bool)
    observed[40:120, 40:152] = True
    # Lower half of observed face has beard; upper edge is bare skin.
    img[80:120, 40:152] = beard
    jaw_zone = np.ones((192, 192), dtype=bool)
    region_uv = np.ones((192, 192), dtype=np.int8)

    _extend_jaw_beard(img, observed, jaw_zone, region_uv, cheek_lightness)
    # Just below the bearded bottom edge should darken toward the beard.
    assert img[126, 96, 0] < 130
    # Just above the bare-skin top edge should remain clean skin.
    assert img[34, 96, 0] > 185

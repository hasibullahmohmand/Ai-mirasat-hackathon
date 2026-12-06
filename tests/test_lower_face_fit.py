from types import SimpleNamespace

import numpy as np

from backend.geometry.lower_face_fit import (
    JAW_OUTLINE,
    _chin_basis,
    _chin_width_basis,
    _scanline_target,
    _width_basis,
    narrow_cheeks_and_jaw,
)
from backend.preprocessing.face_parsing import L


def _face_labels():
    labels = np.full((150, 160), L["background"], dtype=np.uint8)
    labels[25:123, 36:124] = L["face"]
    points = np.zeros((468, 2), dtype=np.float32)
    points[33], points[263], points[152] = (55, 40), (105, 40), (80, 122)
    return labels, points


def test_width_target_uses_visible_skin_and_checks_each_side_independently():
    labels, points = _face_labels()
    labels[68:91, 22:38] = L["hair"]
    labels[68:91, 124:150] = L["neck"]
    target = _scanline_target(labels, points)
    assert target is not None
    y = np.flatnonzero(target.rows == 76)[0]
    assert not target.reliable[y, 0]
    assert target.reliable[y, 1]
    assert target.widths[y, 1] == 44
    assert not target.against_background[y, 1]
    y = np.flatnonzero(target.rows == 100)[0]
    assert target.reliable[y].all()
    assert target.against_background[y].all()
    np.testing.assert_array_equal(target.widths[y], [44, 44])
    assert target.chin_y == 122


def test_chin_height_requires_a_visible_boundary_at_the_landmark():
    labels, points = _face_labels()
    labels[119:130, 74:87] = L["hair"]
    target = _scanline_target(labels, points)
    assert target is not None and target.chin_y is None


def test_width_target_skips_a_face_with_both_sides_occluded():
    labels, points = _face_labels()
    labels[:, :40] = L["hair"]
    labels[:, 121:] = L["hair"]
    assert _scanline_target(labels, points) is None


def test_chin_width_uses_the_visible_boundary_only_when_it_agrees_with_the_jaw_landmarks():
    labels, points = _face_labels()
    points[17] = (80, 91)
    for side, edge in zip(JAW_OUTLINE, (36, 124)):
        points[list(side[:-1]), 0] = edge
        points[list(side[:-1]), 1] = np.linspace(48, 118, len(side) - 1)
    target = _scanline_target(labels, points)
    assert target is not None
    assert target.chin_reliable.sum(axis=0).min() >= 4
    assert not target.chin_reliable[~target.chin_rows].any()

    # Parsing that includes part of the neck should not turn into artificial chin width.
    labels[101:123, 24:136] = L["face"]
    mismatched = _scanline_target(labels, points)
    assert mismatched is not None
    assert not mismatched.chin_reliable[mismatched.rows >= 102].any()


def test_width_controls_can_expand_and_contract_without_moving_the_nose():
    landmarks = np.zeros((68, 3), dtype=np.float32)
    landmarks[36] = [-43, 34, 85]
    landmarks[45] = [43, 34, 85]
    landmarks[8] = [0, -78, 96]
    landmarks[[2, 14], 2] = 21
    vertices = np.array([[0, 0, 130], [-12, -10, 112], [25, -34, 100],
                         [-55, -25, 40], [55, -25, 40], [-70, 1, -12]])
    basis = _width_basis(vertices, landmarks)
    np.testing.assert_array_equal(basis[[0, 1, 2, 5]], np.zeros((4, 8)))
    expansion = basis @ np.full(8, 5)
    contraction = basis @ np.full(8, -5)
    assert expansion[3] < -4 and expansion[4] > 4
    np.testing.assert_allclose(contraction, -expansion)


def test_chin_control_leaves_the_lips_and_nose_fixed():
    landmarks = np.zeros((68, 3), dtype=np.float32)
    landmarks[8] = [0, -78, 96]
    landmarks[57] = [0, -40, 110]
    nose_mouth_chin_neck = np.array([[0, 0, 130], [0, -40, 110], landmarks[8], [0, -110, 80]])
    np.testing.assert_array_equal(_chin_basis(nose_mouth_chin_neck, landmarks), [0, 0, 1, 0])


def test_chin_width_moves_the_sides_of_a_narrow_chin_without_moving_the_center():
    landmarks = np.zeros((68, 3), dtype=np.float32)
    landmarks[8], landmarks[57] = [0, -78, 96], [0, -40, 110]
    landmarks[36], landmarks[45] = [-43, 34, 85], [43, 34, 85]
    vertices = np.array([[-19, -72, 92], [19, -72, 92], landmarks[8], [19, -39, 102]])
    basis = _chin_width_basis(vertices, landmarks)
    delta = basis @ np.array([-4.0, -4.0])
    assert delta[0] > 3 and delta[1] < -3
    np.testing.assert_array_equal(delta[2:], [0, 0])


def test_extra_narrowing_tapers_both_cheeks_and_preserves_central_features():
    landmarks = np.zeros((68, 3), dtype=np.float32)
    landmarks[36], landmarks[45] = [-43, 34, 85], [43, 34, 85]
    landmarks[8], landmarks[30], landmarks[57] = [0, -78, 96], [0, 0, 130], [0, -40, 110]
    landmarks[[2, 14], 2] = 21
    cheeks = np.array([[-55, -25, 38], [-58, -42, 32], [-46, -48, 50],
                       [55, -25, 38], [58, -42, 32], [46, -48, 50]], dtype=np.float32)
    vertices = np.vstack([landmarks, cheeks])
    model = SimpleNamespace(mean=vertices, keypoints68=np.arange(68),
                            split_to_orig=np.arange(len(vertices)), faces=np.array([[68, 69, 70], [71, 72, 73]]))
    delta = narrow_cheeks_and_jaw(model, vertices, 8.0)
    np.testing.assert_allclose(delta[[68, 71], 0], [4.4, -4.4], atol=0.01)
    np.testing.assert_array_equal(delta[[8, 30, 36, 45, 57]], np.zeros((5, 3)))
    np.testing.assert_array_equal(delta[:, 1:], np.zeros((len(vertices), 2)))

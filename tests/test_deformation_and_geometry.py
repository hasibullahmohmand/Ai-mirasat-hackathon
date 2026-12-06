"""Tests for canonical head mesh, anatomical weights, exact mm/deg deformation, and measurements."""

from __future__ import annotations

import numpy as np
import trimesh

from backend.deformation.measurements import compute_anatomical_measurements
from backend.deformation.morph_targets import apply_nose_deformation, load_tool_specs
from backend.deformation.weights import compute_nose_weights_payload
from backend.geometry.canonical_head import load_canonical_head
from backend.geometry.mesh_validation import clean_and_validate_mesh


def test_canonical_head_integrity_and_ipd() -> None:
    tmpl = load_canonical_head(prefer_flame=False)
    verts, faces, normals, uvs, stats = clean_and_validate_mesh(
        tmpl.vertices, tmpl.faces, tmpl.uvs, keep_topology_fixed=True
    )
    assert stats.vertex_count > 5000
    assert stats.invalid_triangles == 0
    assert stats.completeness_score == 1.0

    # Merging the back-of-head UV seam column should yield a closed watertight manifold
    merged = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    assert merged.is_watertight is True

    r_eye = 0.5 * (
        verts[tmpl.landmark_indices["eye_right_outer"]]
        + verts[tmpl.landmark_indices["eye_right_inner"]]
    )
    l_eye = 0.5 * (
        verts[tmpl.landmark_indices["eye_left_outer"]]
        + verts[tmpl.landmark_indices["eye_left_inner"]]
    )
    ipd = float(np.linalg.norm(l_eye - r_eye))
    assert 62.0 <= ipd <= 64.0


def test_all_12_tools_anatomical_isolation_and_accuracy() -> None:
    tmpl = load_canonical_head(prefer_flame=False)
    verts = tmpl.vertices.copy()
    lms = {k: verts[idx] for k, idx in tmpl.landmark_indices.items()}
    payload = compute_nose_weights_payload(verts, lms)
    specs = load_tool_specs()
    assert len(specs) == 12
    assert len(payload["weights"]) == 12

    # 1. Surrounding face (outer eyes, cheeks, forehead) must NEVER move for any nose slider
    eye_idx = tmpl.landmark_indices["eye_left_outer"]
    cheek_idx = tmpl.landmark_indices["cheek_right"]
    forehead_idx = tmpl.landmark_indices["forehead_top"]

    all_changed = {t.id: t.max for t in specs}
    edited_all, _ = apply_nose_deformation(verts, payload, all_changed, faces=tmpl.faces)
    assert np.linalg.norm(edited_all[eye_idx] - verts[eye_idx]) < 1e-4
    assert np.linalg.norm(edited_all[cheek_idx] - verts[cheek_idx]) < 1e-4
    assert np.linalg.norm(edited_all[forehead_idx] - verts[forehead_idx]) < 1e-4

    # 2. Nose length (+4 mm) must move nose_tip downward/anteriorly and keep nasion/forehead fixed
    edited_len, warns_len = apply_nose_deformation(
        verts, payload, {"nose_length": 4.0}, faces=tmpl.faces
    )
    tip_idx = tmpl.landmark_indices["nose_tip"]
    nasion_idx = tmpl.landmark_indices["nasion"]
    assert len(warns_len) == 0
    assert edited_len[tip_idx][1] < verts[tip_idx][1] - 1.5  # elongated downward (-Y)
    assert np.linalg.norm(edited_len[nasion_idx] - verts[nasion_idx]) < 0.25

    # 3. Tip rotation (+15 deg) must increase nasolabial angle without flipping triangles
    edited_rot, warns_rot = apply_nose_deformation(
        verts, payload, {"tip_rotation": 15.0}, faces=tmpl.faces
    )
    assert not any("folded" in w for w in warns_rot)
    meas_rot = compute_anatomical_measurements(verts, edited_rot, tmpl.landmark_indices)
    assert meas_rot["delta"]["nasolabial_angle_deg"] > 5.0
    assert edited_rot[tip_idx][1] > verts[tip_idx][1] + 1.5  # tip rotated upward (+Y)

    # 4. Width sliders must be bilaterally symmetric
    edited_w, _ = apply_nose_deformation(
        verts, payload, {"alar_base_width": -3.0, "tip_width": -2.0}, faces=tmpl.faces
    )
    alar_l = tmpl.landmark_indices["alar_left"]
    alar_r = tmpl.landmark_indices["alar_right"]
    dx_l = float(edited_w[alar_l][0] - verts[alar_l][0])
    dx_r = float(edited_w[alar_r][0] - verts[alar_r][0])
    assert dx_l < -0.5 and dx_r > 0.5  # narrowed toward midline
    assert abs(dx_l + dx_r) < 0.15


def test_surface_fitting_preserves_vertex_spacing_and_correspondence() -> None:
    from backend.geometry.canonical_head import CanonicalHeadTemplate
    from backend.geometry.topology import limit_mesh_deformation, register_arbitrary_mesh_to_canonical

    base = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32)
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    template = CanonicalHeadTemplate(
        topology_id="plane", vertices=base, faces=faces, uvs=base[:, :2], uv_faces=faces,
        landmark_indices={}, face_mask=np.ones(4, dtype=bool), cranium_mask=np.zeros(4, dtype=bool),
    )
    # Even if a cloud has the same count, its ordering need not match the mesh.
    source = (base + [0, 0, 2])[[2, 0, 3, 1]]
    fitted = register_arbitrary_mesh_to_canonical(source, template)
    np.testing.assert_allclose(fitted[:, :2], base[:, :2])
    np.testing.assert_allclose(fitted[:, 2], 2.0)

    flipped = base.copy()
    flipped[2] = [-2.0, -2.0, 0.0]
    protected = limit_mesh_deformation(base, flipped, faces)
    triangles = protected[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    assert np.all(normals[:, 2] > 0)


def test_pixel3dmm_matches_maps_to_photo_ids() -> None:
    import pytest

    from backend.reconstruction.adapters.pixel3dmm import views_for_point_maps

    views = [{"view_id": key} for key in ("front", "right", "left")]
    assert views_for_point_maps(views, ("left", "front"), 2) == [views[2], views[0]]
    with pytest.raises(ValueError, match="source photo"):
        views_for_point_maps(views, (), 2)


def test_texture_completion_preserves_photographed_texels() -> None:
    from backend.geometry.mesh_validation import compute_vertex_normals
    from backend.texture.completion import complete_surface_texture
    from backend.texture.projection import rasterize_uv_surface_maps

    template = load_canonical_head(prefer_flame=True)
    normals = compute_vertex_normals(template.vertices, template.faces)
    valid, positions, _ = rasterize_uv_surface_maps(
        template.vertices, normals, template.faces, template.uvs, 128,
    )
    observed = valid & (positions[:, :, 2] > 35)
    texture = np.zeros((128, 128, 3), dtype=np.uint8)
    texture[observed] = [180, 140, 115]
    texture[observed & (positions[:, :, 1] > 40)] = [25, 23, 21]
    result = complete_surface_texture(
        texture, observed.astype(np.uint8) * 255,
        template.vertices, normals, template.faces, template.uvs,
    )
    np.testing.assert_array_equal(result[observed], texture[observed])
    assert np.all(result[valid & ~observed].sum(axis=1) > 0)
    assert result.dtype == np.uint8


def test_keyframes_use_angles_and_sharpness_instead_of_upload_order() -> None:
    from backend.reconstruction.view_selection import select_view_indices

    views = [
        {"view_id": str(i), "yaw": yaw, "pitch": 0, "blur_score": sharp,
         "rgb": np.full((8, 8, 3), i, dtype=np.uint8)}
        for i, (yaw, sharp) in enumerate(((0, 80), (2, 15), (-85, 100), (85, 100), (-45, 90), (45, 90)))
    ]
    selected = [views[i]["view_id"] for i in select_view_indices(views, 4)]
    reversed_views = list(reversed(views))
    reordered = [reversed_views[i]["view_id"] for i in select_view_indices(reversed_views, 4)]
    assert selected == reordered
    assert selected[0] == "0"
    assert {"2", "3"} <= set(selected)
    assert "1" not in selected
    assert select_view_indices([], 4) == []
    assert select_view_indices(views, 0) == []

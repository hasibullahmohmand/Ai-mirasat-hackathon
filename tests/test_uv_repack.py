"""UV layout repair: collapsed and overlapping triangles get their own texels; indices are preserved."""

import numpy as np

from backend.texture.fusion import pad_texture, plan_uv_repair, rasterize_uv


def _grid(n=8):
    ys, xs = np.mgrid[0:n, 0:n]
    pos = np.stack([xs.ravel(), ys.ravel(), np.zeros(n * n)], 1).astype(np.float64) * 5.0
    uvs = np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float64) / (n - 1) * 0.4 + 0.05  # leaves free space
    faces = []
    for y in range(n - 1):
        for x in range(n - 1):
            i = y * n + x
            faces += [[i, i + 1, i + n], [i + 1, i + n + 1, i + n]]
    return pos, uvs, np.asarray(faces)


def _texels(layout, t):
    ras = rasterize_uv(layout.uvs, layout.faces, layout.size)
    return int((ras.tri == t).sum())


def test_collapsed_triangle_gets_own_texels_and_indices_are_preserved():
    pos, uvs, faces = _grid()
    t = 10
    uvs = uvs.copy()
    uvs[faces[t, 1]] = uvs[faces[t, 0]] + 1e-6  # squeeze triangle t in UV
    lay = plan_uv_repair(faces, uvs, pos, 256)
    assert t in lay.tris
    assert np.array_equal(lay.uvs[: len(uvs)], uvs) and np.array_equal(lay.src[: len(uvs)], np.arange(len(uvs)))
    assert np.array_equal(lay.src[lay.faces[t]], faces[t])  # new corners copy the original vertices
    assert _texels(lay, t) > 20


def test_overlapping_triangle_is_moved_out():
    pos, uvs, faces = _grid()
    faces = np.vstack([faces, faces[:1]])  # a second triangle drawn on exactly the same texels
    pos = pos.copy()
    lay = plan_uv_repair(faces, uvs, pos, 256)
    assert 0 in lay.tris or len(faces) - 1 not in lay.tris  # the overdrawn one is repacked
    assert all(_texels(lay, t) > 0 for t in (0, len(faces) - 1))


def test_clean_layout_is_untouched_and_padding_fills_borders():
    pos, uvs, faces = _grid()
    lay = plan_uv_repair(faces, uvs, pos, 128)
    assert len(lay.tris) == 0 and lay.faces is faces
    tex = np.zeros((128, 128, 3), np.uint8)
    ras = rasterize_uv(uvs, faces, 128)
    tex[ras.ys, ras.xs] = 200
    padded = pad_texture(tex, faces, uvs, iters=3)
    assert (padded > 0).sum() > (tex > 0).sum()

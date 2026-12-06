"""Multi-view photographic UV texture projection, visibility testing, color correction, and blending."""

from backend.texture.blending import build_multiview_texture
from backend.texture.color_correction import normalize_views_to_anchor
from backend.texture.projection import rasterize_uv_surface_maps
from backend.texture.uv_mapping import ensure_uv_coordinates
from backend.texture.visibility import render_camera_depth_buffer

__all__ = [
    "ensure_uv_coordinates",
    "rasterize_uv_surface_maps",
    "render_camera_depth_buffer",
    "normalize_views_to_anchor",
    "build_multiview_texture",
]

"""JSON exporters for slider changes, anatomical measurements, and run metadata."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from backend.deformation.morph_targets import load_tool_specs


def export_changes_json(
    output_path: Path,
    workflow_id: str,
    changes: dict[str, float],
    calibrated: bool = False,
) -> Path:
    """Export rhinoplasty slider adjustments in exact Section 19 schema."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tool_ids = [t.id for t in load_tool_specs()]
    ordered_changes = {tid: round(float(changes.get(tid, 0.0)), 3) for tid in tool_ids}
    payload = {
        "workflow": workflow_id,
        "scale": {
            "unit": "mm",
            "calibrated": calibrated,
        },
        "changes": ordered_changes,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def export_measurements_json(output_path: Path, measurements: dict[str, Any]) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(measurements, indent=2), encoding="utf-8")
    return output_path


def export_metadata_json(output_path: Path, metadata: dict[str, Any]) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return output_path

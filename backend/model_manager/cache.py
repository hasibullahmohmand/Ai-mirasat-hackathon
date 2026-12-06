"""Model cache path resolution and disk helpers."""

from __future__ import annotations

import shutil
from pathlib import Path

from backend.config import Settings, get_settings


class ModelCache:
    """Manages local model checkpoint storage and temporary .part download paths."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.root = self.settings.model_root

    def resolve_checkpoint_path(self, relative_path: str) -> Path:
        """Resolve a checkpoint path under MODEL_ROOT without escaping root."""
        cleaned = relative_path.lstrip("/")
        resolved = (self.root / cleaned).resolve()
        root_resolved = self.root.resolve()
        if resolved != root_resolved and root_resolved not in resolved.parents:
            raise ValueError(f"Unsafe checkpoint path outside MODEL_ROOT: {relative_path}")
        return resolved

    def part_path(self, target_path: Path) -> Path:
        """Return the temporary .part path for an in-progress download."""
        return target_path.with_name(f"{target_path.name}.part")

    def ensure_parent(self, target_path: Path) -> None:
        """Create parent directories for a checkpoint."""
        target_path.parent.mkdir(parents=True, exist_ok=True)

    def disk_free_gb(self) -> float:
        """Return free disk space in GB on the MODEL_ROOT filesystem."""
        usage = shutil.disk_usage(self.root)
        return round(usage.free / (1024**3), 2)

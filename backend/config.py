"""Application configuration and path resolution for NoseLab."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _is_dir_writable(path: Path) -> bool:
    """Return True if path exists and is writable by the current user."""
    return path.exists() and path.is_dir() and os.access(path, os.W_OK | os.R_OK)


def resolve_model_root(configured_root: str) -> tuple[Path, bool, str | None]:
    """
    Resolve MODEL_ROOT safely.

    Order:
    1. Configured MODEL_ROOT if it exists & is writable, or its parent is writable so we can create it.
    2. '/models' if it exists & is writable.
    3. Fallback '<project_root>/models' (auto-created).

    Returns (resolved_path, using_fallback, setup_hint).
    """
    preferred = Path(configured_root).expanduser()
    try:
        if _is_dir_writable(preferred) or (not preferred.exists() and os.access(preferred.parent, os.W_OK)):
            preferred.mkdir(parents=True, exist_ok=True)
            return preferred, False, None
    except OSError:
        pass

    system_models = Path("/models")
    if configured_root != "/models" and _is_dir_writable(system_models):
        hint = (
            f"Preferred MODEL_ROOT '{configured_root}' is not writable; using system store '{system_models}'."
        )
        return system_models, True, hint

    fallback = PROJECT_ROOT / "models"
    fallback.mkdir(parents=True, exist_ok=True)
    hint = (
        f"Preferred MODEL_ROOT '{configured_root}' is not writable; using fallback '{fallback}'. "
        f"To enable '/models', run: sudo mkdir -p /models && sudo chown $USER:$USER /models"
    )
    return fallback, True, hint


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    model_root_configured: str = Field(default="/models", alias="MODEL_ROOT")
    device: str = Field(default="auto", alias="DEVICE")
    precision: str = Field(default="auto", alias="PRECISION")

    auto_download: bool = Field(default=True, alias="AUTO_DOWNLOAD")
    auto_download_max_mb: float = Field(default=100.0, alias="AUTO_DOWNLOAD_MAX_MB")

    max_input_images: int = Field(default=16, alias="MAX_INPUT_IMAGES")
    video_sample_fps: float = Field(default=10.0, alias="VIDEO_SAMPLE_FPS")
    texture_resolution: int = Field(default=2048, alias="TEXTURE_RESOLUTION")

    api_host: str = Field(default="127.0.0.1", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")

    @property
    def project_root(self) -> Path:
        return PROJECT_ROOT

    @property
    def configs_dir(self) -> Path:
        return PROJECT_ROOT / "configs"

    @property
    def third_party_dir(self) -> Path:
        return PROJECT_ROOT / "third_party"

    @property
    def workspace_dir(self) -> Path:
        return PROJECT_ROOT / "workspace"

    @property
    def uploads_dir(self) -> Path:
        return self.workspace_dir / "uploads"

    @property
    def jobs_dir(self) -> Path:
        return self.workspace_dir / "jobs"

    @property
    def outputs_dir(self) -> Path:
        return self.workspace_dir / "outputs"

    @property
    def model_root_info(self) -> tuple[Path, bool, str | None]:
        return resolve_model_root(self.model_root_configured)

    @property
    def model_root(self) -> Path:
        return self.model_root_info[0]

    def ensure_directories(self) -> None:
        """Create required workspace and model cache directories and configure cache env vars."""
        for directory in (self.uploads_dir, self.jobs_dir, self.outputs_dir):
            directory.mkdir(parents=True, exist_ok=True)

        root = self.model_root
        cache_dirs = {
            "HF_HOME": root / "cache" / "huggingface",
            "TORCH_HOME": root / "cache" / "torch",
            "MODELSCOPE_CACHE": root / "cache" / "modelscope",
            "XDG_CACHE_HOME": root / "cache",
            "DOWNLOADS_CACHE": root / "cache" / "downloads",
        }
        for env_key, cache_path in cache_dirs.items():
            cache_path.mkdir(parents=True, exist_ok=True)
            if env_key != "DOWNLOADS_CACHE":
                os.environ.setdefault(env_key, str(cache_path))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings

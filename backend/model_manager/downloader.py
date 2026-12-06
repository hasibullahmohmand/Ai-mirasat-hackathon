"""Resumable HTTP checkpoint downloader with .part staging and auto-download guardrails."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

import httpx

from backend.config import Settings, get_settings
from backend.model_manager.cache import ModelCache
from backend.model_manager.registry import ModelRegistry, get_registry
from backend.model_manager.validator import ModelValidator
from backend.schemas.models import DownloadProgressResponse

logger = logging.getLogger(__name__)


class ModelDownloader:
    """Downloads missing checkpoints safely using .part files and resume headers."""

    def __init__(
        self,
        settings: Settings | None = None,
        registry: ModelRegistry | None = None,
        cache: ModelCache | None = None,
        validator: ModelValidator | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.registry = registry or get_registry()
        self.cache = cache or ModelCache(self.settings)
        self.validator = validator or ModelValidator(self.settings, self.registry, self.cache)

    def download_file_sync(
        self,
        url: str,
        target_path: Path,
        force: bool = False,
        progress_cb: Callable[[int, int | None], None] | None = None,
    ) -> Path:
        """Synchronously download a single checkpoint with HTTP Range resume."""
        self.cache.ensure_parent(target_path)
        part_path = self.cache.part_path(target_path)

        if target_path.exists() and not force:
            return target_path

        if force and part_path.exists():
            part_path.unlink()

        resume_from = part_path.stat().st_size if part_path.exists() else 0
        headers: dict[str, str] = {"User-Agent": "NoseLab-ModelManager/1.0"}
        if resume_from > 0:
            headers["Range"] = f"bytes={resume_from}-"

        with httpx.Client(follow_redirects=True, timeout=60.0) as client:
            with client.stream("GET", url, headers=headers) as response:
                if response.status_code == 416:
                    # Range unsatisfiable; start fresh.
                    resume_from = 0
                    part_path.unlink(missing_ok=True)
                    return self.download_file_sync(url, target_path, force=True, progress_cb=progress_cb)

                response.raise_for_status()
                is_partial = response.status_code == 206
                mode = "ab" if is_partial else "wb"
                written = resume_from if is_partial else 0
                total_len_header = response.headers.get("content-length")
                total_bytes = (
                    (written + int(total_len_header))
                    if total_len_header and total_len_header.isdigit()
                    else None
                )

                with open(part_path, mode) as f:
                    for chunk in response.iter_bytes(chunk_size=1024 * 256):
                        if chunk:
                            f.write(chunk)
                            written += len(chunk)
                            if progress_cb:
                                progress_cb(written, total_bytes)

        part_path.replace(target_path)
        return target_path

    def ensure_auto_downloadable(self, model_id: str) -> bool:
        """
        Automatically download missing checkpoints for `model_id` if eligible
        (`AUTO_DOWNLOAD=true` and `size_mb <= AUTO_DOWNLOAD_MAX_MB`).
        """
        if not self.settings.auto_download:
            return self.validator.validate_model(model_id).available

        deps = self.registry.resolve_transitive_dependencies([model_id])
        for mid in deps:
            status = self.validator.validate_model(mid)
            if status.available:
                continue
            for cp in status.checkpoints:
                if cp.valid:
                    continue
                if cp.auto_downloadable and cp.url:
                    target = Path(cp.resolved_path)
                    try:
                        logger.info("Auto-downloading small checkpoint %s -> %s", cp.url, target)
                        self.download_file_sync(cp.url, target)
                    except Exception as exc:
                        logger.warning("Auto-download failed for %s: %s", mid, exc)
        return self.validator.validate_model(model_id).available

    def download_model(self, model_id: str, force: bool = False) -> DownloadProgressResponse:
        """Download all downloadable checkpoints for a model and its dependencies."""
        spec = self.registry.get_model(model_id)
        if not spec:
            return DownloadProgressResponse(
                model_id=model_id,
                status="error",
                message=f"Unknown model id '{model_id}'.",
            )

        deps = self.registry.resolve_transitive_dependencies([model_id])
        downloaded: list[str] = []
        manual_list: list[dict[str, str]] = []

        for mid in deps:
            m_spec = self.registry.get_model(mid)
            if not m_spec:
                continue
            m_status = self.validator.validate_model(mid)
            if m_status.available and not force:
                continue

            for cp in m_status.checkpoints:
                if cp.valid and not force:
                    continue
                if cp.url and not cp.requires_auth and not cp.requires_manual:
                    target = Path(cp.resolved_path)
                    try:
                        self.download_file_sync(cp.url, target, force=force)
                        downloaded.append(str(target))
                    except Exception as exc:
                        manual_list.append(
                            {
                                "model_id": mid,
                                "filename": cp.filename,
                                "target_path": cp.resolved_path,
                                "url": cp.url or cp.download_page or "",
                                "reason": f"Download error: {exc}",
                            }
                        )
                else:
                    manual_list.append(
                        {
                            "model_id": mid,
                            "filename": cp.filename,
                            "target_path": cp.resolved_path,
                            "url": cp.download_page or cp.url or m_spec.get("repository", ""),
                            "reason": cp.message,
                        }
                    )

        if manual_list:
            return DownloadProgressResponse(
                model_id=model_id,
                status="manual_required",
                message="Some checkpoints require manual download or authentication.",
                downloaded_files=downloaded,
                manual_instructions=manual_list,
            )

        if downloaded:
            return DownloadProgressResponse(
                model_id=model_id,
                status="completed",
                message=f"Downloaded {len(downloaded)} checkpoint file(s).",
                downloaded_files=downloaded,
            )

        return DownloadProgressResponse(
            model_id=model_id,
            status="already_ready",
            message=f"All checkpoints for '{model_id}' are already valid locally.",
        )

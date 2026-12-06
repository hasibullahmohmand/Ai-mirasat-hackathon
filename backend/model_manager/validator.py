"""Checkpoint, dependency, and hardware validator."""

from __future__ import annotations

import ctypes.util
import hashlib
import os
from pathlib import Path
from typing import Any

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from backend.config import Settings, get_settings
from backend.model_manager.cache import ModelCache
from backend.model_manager.registry import ModelRegistry, get_registry
from backend.schemas.models import (
    CheckpointStatus,
    ExperimentalCompatibility,
    ModelInfo,
    ModelStatus,
    WorkflowInfo,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class ModelValidator:
    """Validates checkpoints, third-party repositories, native SDKs, and GPU compatibility."""

    def __init__(
        self,
        settings: Settings | None = None,
        registry: ModelRegistry | None = None,
        cache: ModelCache | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.registry = registry or get_registry()
        self.cache = cache or ModelCache(self.settings)

    def _check_hardware(self, spec: dict[str, Any]) -> tuple[bool, str | None]:
        device_req = spec.get("device", "cpu")
        if device_req == "cuda":
            if torch is None or not torch.cuda.is_available():
                return False, "CUDA GPU (and PyTorch CUDA runtime) is required for this model."
            min_vram = float(spec.get("min_vram_mb", 0))
            if min_vram > 0:
                total_mb = torch.cuda.get_device_properties(0).total_memory / (1024**2)
                if total_mb + 256 < min_vram:
                    return (
                        False,
                        f"Requires ~{int(min_vram)} MB VRAM; GPU provides {int(total_mb)} MB.",
                    )

        native_lib = spec.get("requires_native_sdk")
        if native_lib:
            sdk_dir = self.cache.root / "maxine" / "sdk"
            has_local = sdk_dir.exists() and any(sdk_dir.rglob(f"*{native_lib}*"))
            has_sys = ctypes.util.find_library(native_lib.replace("lib", "").split(".")[0]) is not None
            if not (has_local or has_sys):
                return (
                    False,
                    f"Native SDK library '{native_lib}' not found in {sdk_dir} or system library path.",
                )
        if spec.get("third_party_dir") == "third_party/vggt_omega":
            package = self.settings.third_party_dir / "vggt_omega" / "vggt_omega"
            if not (package / "models").is_dir():
                return False, "VGGT-Omega checkpoint needs its official Python source in third_party/vggt_omega."
        return True, None

    def validate_checkpoint(self, cp_spec: dict[str, Any]) -> CheckpointStatus:
        rel_path = cp_spec["path"]
        resolved = self.cache.resolve_checkpoint_path(rel_path)
        if not resolved.is_file():
            supplied = self.settings.third_party_dir / rel_path
            if rel_path in ("vggt_omega/vggt_omega.pt", "mica/mica.tar") and supplied.is_file():
                resolved = supplied
        size_mb = cp_spec.get("size_mb")
        url = cp_spec.get("url")
        download_page = cp_spec.get("download_page")
        required = bool(cp_spec.get("required", True))
        requires_auth = bool(cp_spec.get("requires_auth", False))
        requires_manual = bool(cp_spec.get("requires_manual", False))

        auto_flag = cp_spec.get("auto_download")
        if auto_flag is None:
            auto_downloadable = bool(
                url
                and not requires_auth
                and not requires_manual
                and size_mb is not None
                and float(size_mb) <= float(self.settings.auto_download_max_mb)
            )
        else:
            auto_downloadable = bool(auto_flag and url and not requires_auth and not requires_manual)

        exists = resolved.exists() and resolved.is_file()
        actual_size_mb: float | None = None
        valid = False
        status = "missing"
        message = f"Missing checkpoint at {resolved}"

        if exists:
            size_bytes = resolved.stat().st_size
            actual_size_mb = round(size_bytes / (1024 * 1024), 3)
            if size_bytes <= 0:
                status = "invalid"
                message = f"Checkpoint file is empty (0 bytes): {resolved}"
            else:
                expected_sha = cp_spec.get("sha256")
                if expected_sha and _sha256_file(resolved) != expected_sha:
                    status = "invalid"
                    message = f"Checksum mismatch for {resolved}; re-download recommended."
                elif size_mb and float(size_mb) >= 1.0 and actual_size_mb < float(size_mb) * 0.25:
                    status = "invalid"
                    message = (
                        f"Incomplete checkpoint ({actual_size_mb:.1f} MB vs expected ~{size_mb} MB): {resolved}"
                    )
                else:
                    valid = True
                    status = "ready"
                    message = f"Verified locally ({actual_size_mb:.2f} MB)."
        else:
            if requires_auth:
                status = "requires_auth"
                message = (
                    f"Authentication/registration required. Download manually to {resolved}"
                    + (f" ({download_page})" if download_page else "")
                )
            elif requires_manual or not url:
                status = "requires_manual_download"
                message = (
                    f"Manual download required into {resolved}"
                    + (f" from {download_page}" if download_page else "")
                )
            elif auto_downloadable:
                status = "auto_downloadable"
                message = f"Eligible for automatic download ({size_mb} MB)."
            else:
                status = "missing"
                message = f"Missing ({size_mb or '?'} MB). Can be downloaded on demand."

        return CheckpointStatus(
            filename=cp_spec["filename"],
            path=rel_path,
            resolved_path=str(resolved),
            exists=exists,
            valid=valid,
            size_mb=float(size_mb) if size_mb is not None else None,
            actual_size_mb=actual_size_mb,
            url=url,
            download_page=download_page,
            required=required,
            auto_downloadable=auto_downloadable,
            requires_auth=requires_auth,
            requires_manual=requires_manual,
            status=status,  # type: ignore[arg-type]
            message=message,
        )

    def validate_model(self, model_id: str) -> ModelStatus:
        spec = self.registry.get_model(model_id)
        if not spec:
            return ModelStatus(
                model_id=model_id,
                available=False,
                status="missing_dependency",
                hardware_compatible=False,
                instructions=f"Unknown model id '{model_id}'.",
            )

        hw_ok, hw_msg = self._check_hardware(spec)
        cp_statuses = [self.validate_checkpoint(cp) for cp in spec.get("checkpoints", [])]

        missing_deps: list[str] = []
        for dep_id in spec.get("dependencies", []):
            dep_status = self.validate_model(dep_id)
            if not dep_status.available:
                missing_deps.append(dep_id)

        req_cps = [cp for cp in cp_statuses if cp.required]
        all_req_valid = all(cp.valid for cp in req_cps)

        if not hw_ok:
            overall = "incompatible_hardware"
        elif all_req_valid and not missing_deps:
            overall = "ready"
        elif missing_deps and all_req_valid:
            overall = "missing_dependency"
        elif any(cp.status == "invalid" for cp in req_cps):
            overall = "invalid_checkpoint"
        elif any(cp.status == "requires_auth" for cp in req_cps):
            overall = "requires_auth"
        elif any(cp.status == "requires_manual_download" for cp in req_cps):
            overall = "requires_manual_download"
        elif req_cps and all(cp.valid or cp.auto_downloadable for cp in req_cps):
            overall = "auto_downloadable"
        else:
            overall = "missing_checkpoints"

        instructions_parts: list[str] = []
        if hw_msg:
            instructions_parts.append(hw_msg)
        for cp in req_cps:
            if not cp.valid:
                instructions_parts.append(cp.message)
        if missing_deps:
            instructions_parts.append(f"Missing dependency models: {', '.join(missing_deps)}")

        return ModelStatus(
            model_id=model_id,
            available=(overall == "ready"),
            status=overall,  # type: ignore[arg-type]
            hardware_compatible=hw_ok,
            hardware_message=hw_msg,
            missing_dependencies=missing_deps,
            checkpoints=cp_statuses,
            instructions=" | ".join(instructions_parts) if instructions_parts else None,
        )

    def list_model_infos(self) -> list[ModelInfo]:
        result: list[ModelInfo] = []
        for mid, spec in self.registry.list_models().items():
            status = self.validate_model(mid)
            result.append(
                ModelInfo(
                    id=mid,
                    name=spec.get("name", mid),
                    provider=spec.get("provider", "Unknown"),
                    type=spec.get("type", "model"),
                    repository=spec.get("repository"),
                    third_party_dir=spec.get("third_party_dir"),
                    device=spec.get("device", "cuda"),
                    min_vram_mb=int(spec.get("min_vram_mb", 0)),
                    license=spec.get("license", "Unknown"),
                    commercial_use=bool(spec.get("commercial_use", False)),
                    notes=spec.get("notes"),
                    dependencies=list(spec.get("dependencies", [])),
                    requires_native_sdk=spec.get("requires_native_sdk"),
                    status=status,
                )
            )
        return result

    def validate_workflow(self, wf_spec: dict[str, Any]) -> WorkflowInfo:
        deps = self.registry.resolve_transitive_dependencies(wf_spec.get("dependencies", []))
        missing: list[str] = []
        all_auto = True
        for mid in deps:
            st = self.validate_model(mid)
            if not st.available:
                missing.append(mid)
                if st.status != "auto_downloadable":
                    all_auto = False

        ready = len(missing) == 0
        if ready:
            summary = "Ready locally"
        elif all_auto:
            summary = f"Auto-downloads on first run ({', '.join(missing)})"
        else:
            summary = f"Missing checkpoints/SDK: {', '.join(missing)}"

        return WorkflowInfo(
            id=wf_spec["id"],
            order=int(wf_spec.get("order", 99)),
            name=wf_spec["name"],
            provider=wf_spec.get("provider", "Unknown"),
            category=wf_spec.get("category", "direct"),
            priority=wf_spec.get("priority", "A"),
            experimental=bool(wf_spec.get("experimental", False)),
            backbone_id=wf_spec.get("backbone_id"),
            fitting_id=wf_spec.get("fitting_id"),
            purpose_en=wf_spec.get("purpose_en", ""),
            purpose_tr=wf_spec.get("purpose_tr", ""),
            dependencies=deps,
            supported_inputs=list(wf_spec.get("supported_inputs", ["photos"])),
            estimated_time_sec=int(wf_spec.get("estimated_time_sec", 30)),
            estimated_vram_mb=int(wf_spec.get("estimated_vram_mb", 2000)),
            topology_id=wf_spec.get("topology_id", "noselab_canonical_v1"),
            ready=ready,
            auto_downloadable=all_auto and not ready,
            missing_models=missing,
            status_summary=summary,
        )

    def list_workflow_infos(self) -> tuple[list[WorkflowInfo], ExperimentalCompatibility]:
        workflows = [self.validate_workflow(w) for w in self.registry.list_workflows()]
        opts = self.registry.get_experimental_options()
        return workflows, ExperimentalCompatibility(**opts)

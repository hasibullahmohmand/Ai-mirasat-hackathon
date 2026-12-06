"""GPU memory and sequential model lifecycle manager."""

from __future__ import annotations

import gc
import threading
import traceback
from contextlib import contextmanager
from typing import Any, Callable, Iterator, TypeVar

try:
    import torch
except ImportError:  # pragma: no cover - allows CPU/test execution before torch finishes installing
    torch = None  # type: ignore[assignment]

from backend.config import Settings, get_settings


StageResult = TypeVar("StageResult")


class GPUMemoryManager:
    """
    Ensures sequential model execution, automatic dtype selection (bfloat16 on Blackwell/Ampere+),
    peak VRAM tracking, and explicit unloading between models.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._lock = threading.RLock()
        self._last_peak_vram_mb: float = 0.0

    @property
    def cuda_available(self) -> bool:
        if torch is None or self.settings.device.lower() == "cpu":
            return False
        return bool(torch.cuda.is_available())

    @property
    def device(self) -> Any:
        if torch is None:
            return "cpu"
        if self.cuda_available:
            return torch.device("cuda:0")
        return torch.device("cpu")

    @property
    def dtype(self) -> Any:
        if torch is None:
            return "float32"
        pref = self.settings.precision.lower()
        if pref == "fp32":
            return torch.float32
        if pref == "fp16":
            return torch.float16
        if pref == "bf16":
            return torch.bfloat16
        if self.cuda_available:
            major, _ = torch.cuda.get_device_capability(0)
            return torch.bfloat16 if major >= 8 else torch.float16
        return torch.float32

    def hardware_summary(self) -> dict[str, Any]:
        if torch is None:
            return {
                "cuda_available": False,
                "gpu_name": None,
                "gpu_vram_total_mb": None,
                "gpu_vram_free_mb": None,
                "cuda_version": None,
                "torch_version": "not_installed",
                "device_selected": "cpu",
                "precision_selected": "fp32",
            }
        if not self.cuda_available:
            return {
                "cuda_available": False,
                "gpu_name": None,
                "gpu_vram_total_mb": None,
                "gpu_vram_free_mb": None,
                "cuda_version": torch.version.cuda,
                "torch_version": torch.__version__,
                "device_selected": "cpu",
                "precision_selected": "fp32",
            }
        props = torch.cuda.get_device_properties(0)
        free_bytes, total_bytes = torch.cuda.mem_get_info(0)
        return {
            "cuda_available": True,
            "gpu_name": props.name,
            "gpu_vram_total_mb": round(total_bytes / (1024**2), 1),
            "gpu_vram_free_mb": round(free_bytes / (1024**2), 1),
            "cuda_version": torch.version.cuda,
            "torch_version": torch.__version__,
            "device_selected": str(self.device),
            "precision_selected": str(self.dtype).replace("torch.", ""),
        }

    @contextmanager
    def inference_session(self) -> Iterator[None]:
        """Keep workflow stages together and isolate peak memory per job."""
        with self._lock:
            self.reset_peak_vram()
            yield

    def reset_peak_vram(self) -> None:
        with self._lock:
            self._last_peak_vram_mb = 0.0
            if self.cuda_available and torch.cuda.memory_stats(0):
                torch.cuda.reset_peak_memory_stats(0)

    def run_model(
        self,
        model_id: str,
        factory: Callable[[Any, Any], Any],
        infer: Callable[[Any], StageResult],
        inference_mode: bool = True,
    ) -> StageResult:
        """Run one model and return CPU results after releasing its weights and temporaries."""
        with self._lock:
            model = None
            cuda = self.cuda_available
            try:
                model = factory(self.device, self.dtype)
                if torch is not None and inference_mode:
                    with torch.inference_mode():
                        return infer(model)
                return infer(model)
            except Exception as exc:
                if exc.__traceback__ is not None:
                    traceback.clear_frames(exc.__traceback__)
                if hasattr(exc, "add_note"):
                    exc.add_note(f"Model stage: {model_id}")
                raise
            finally:
                if cuda and torch.cuda.is_initialized():
                    peak = torch.cuda.max_memory_allocated(0) / (1024**2)
                    self._last_peak_vram_mb = round(max(self._last_peak_vram_mb, peak), 2)
                del model
                gc.collect()
                if cuda and torch.cuda.is_initialized():
                    torch.cuda.empty_cache()

    @property
    def last_peak_vram_mb(self) -> float:
        return self._last_peak_vram_mb


_gpu_manager: GPUMemoryManager | None = None


def get_gpu_manager() -> GPUMemoryManager:
    global _gpu_manager
    if _gpu_manager is None:
        _gpu_manager = GPUMemoryManager()
    return _gpu_manager

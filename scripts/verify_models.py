#!/usr/bin/env python3
"""Verify GPU readiness, local model checkpoints, licenses, and workflow availability."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.config import get_settings
from backend.model_manager.loader import get_gpu_manager
from backend.model_manager.validator import ModelValidator


def main() -> int:
    settings = get_settings()
    gpu = get_gpu_manager().hardware_summary()
    validator = ModelValidator(settings=settings)
    mroot, using_fb, hint = settings.model_root_info

    print("=== NoseLab System & Hardware ===")
    print(f"CUDA Available : {gpu['cuda_available']}")
    if gpu["cuda_available"]:
        print(f"GPU            : {gpu['gpu_name']} ({gpu['gpu_vram_free_mb']}/{gpu['gpu_vram_total_mb']} MB free)")
        print(f"Precision      : {gpu['precision_selected']} (PyTorch {gpu['torch_version']})")
    print(f"MODEL_ROOT     : {mroot} (configured={settings.model_root_configured}, fallback={using_fb})")
    if hint:
        print(f"Setup Note     : {hint}")

    print("\n=== Registered Models & Licenses ===")
    for m in validator.list_model_infos():
        comm = "Commercial OK" if m.commercial_use else "Non-Commercial / Check License"
        print(f"  {m.id:<26} | {m.status.status:<24} | {comm:<29} | {m.license}")

    print("\n=== Reconstruction Workflows (12 Plan + Built-in Baseline) ===")
    workflows, _ = validator.list_workflow_infos()
    for w in workflows:
        tag = "READY" if w.ready else ("AUTO-DL" if w.auto_downloadable else "MISSING")
        exp = " [EXP]" if w.experimental else ""
        print(f"  {w.order:>2}. {w.id:<22} | Pri {w.priority} | {tag:<7} | ~{w.estimated_time_sec:>2}s{exp:<6} | {w.status_summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

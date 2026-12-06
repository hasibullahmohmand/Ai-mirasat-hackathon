#!/usr/bin/env python3
"""CLI utility for checking and downloading NoseLab model checkpoints."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.config import get_settings
from backend.model_manager.downloader import ModelDownloader
from backend.model_manager.validator import ModelValidator


def main() -> int:
    parser = argparse.ArgumentParser(description="NoseLab centralized model downloader")
    parser.add_argument("--list", action="store_true", help="List all registered models and status")
    parser.add_argument("--all-small", action="store_true", help="Auto-download all small (<AUTO_DOWNLOAD_MAX_MB) checkpoints")
    parser.add_argument("--model", type=str, help="Download checkpoints for a specific model ID")
    parser.add_argument("--workflow", type=str, help="Download checkpoints for all models used by a workflow ID")
    parser.add_argument("--force", action="store_true", help="Force re-download even if file exists")
    args = parser.parse_args()

    settings = get_settings()
    validator = ModelValidator(settings=settings)
    downloader = ModelDownloader(settings=settings, validator=validator)

    if args.list or not any([args.all_small, args.model, args.workflow]):
        print(f"Resolved MODEL_ROOT: {settings.model_root}")
        for m in validator.list_model_infos():
            print(f"- {m.id:<26} [{m.status.status:<24}] {m.name} ({m.provider})")
        return 0

    if args.all_small:
        for m in validator.list_model_infos():
            for cp in m.status.checkpoints:
                if cp.auto_downloadable and not cp.valid:
                    print(f"Downloading small checkpoint: {m.id} -> {cp.resolved_path}")
                    res = downloader.download_model(m.id, force=args.force)
                    print(f"  {res.status}: {res.message}")
        return 0

    target_models: list[str] = []
    if args.model:
        target_models.append(args.model)
    if args.workflow:
        wf = validator.registry.get_workflow(args.workflow)
        if not wf:
            print(f"Unknown workflow: {args.workflow}", file=sys.stderr)
            return 1
        target_models.extend(wf.get("dependencies", []))

    for mid in target_models:
        print(f"Processing model '{mid}'...")
        res = downloader.download_model(mid, force=args.force)
        print(f"  Status: {res.status} — {res.message}")
        for f in res.downloaded_files:
            print(f"  Downloaded: {f}")
        for m in res.manual_instructions:
            print(f"  Manual required [{m['filename']}]: {m['reason']} -> target: {m['target_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

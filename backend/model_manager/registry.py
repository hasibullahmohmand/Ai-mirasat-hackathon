"""YAML-backed model and workflow registry."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import yaml

from backend.config import Settings, get_settings


class ModelRegistry:
    """Loads and queries registered AI models, dependencies, and reconstruction workflows."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._models: dict[str, dict[str, Any]] = {}
        self._workflows: list[dict[str, Any]] = []
        self._workflows_by_id: dict[str, dict[str, Any]] = {}
        self._experimental_options: dict[str, list[dict[str, str]]] = {
            "backbones": [],
            "fittings": [],
        }
        self._reconstruction_cfg: dict[str, Any] = {}
        self._deformation_tools: list[dict[str, Any]] = []
        self.reload()

    def reload(self) -> None:
        models_path = self.settings.configs_dir / "models.yaml"
        workflows_path = self.settings.configs_dir / "workflows.yaml"
        recon_path = self.settings.configs_dir / "reconstruction.yaml"
        deform_path = self.settings.configs_dir / "deformation.yaml"

        with open(models_path, "r", encoding="utf-8") as f:
            raw_models = yaml.safe_load(f) or {}
        self._models = raw_models.get("models", {})

        with open(workflows_path, "r", encoding="utf-8") as f:
            raw_wf = yaml.safe_load(f) or {}
        self._workflows = raw_wf.get("workflows", [])
        self._workflows_by_id = {w["id"]: w for w in self._workflows}
        self._experimental_options = raw_wf.get(
            "compatible_experimental", {"backbones": [], "fittings": []}
        )

        with open(recon_path, "r", encoding="utf-8") as f:
            self._reconstruction_cfg = yaml.safe_load(f) or {}

        with open(deform_path, "r", encoding="utf-8") as f:
            raw_def = yaml.safe_load(f) or {}
        self._deformation_tools = raw_def.get("tools", [])

    def list_models(self) -> dict[str, dict[str, Any]]:
        return dict(self._models)

    def get_model(self, model_id: str) -> dict[str, Any] | None:
        return self._models.get(model_id)

    def list_workflows(self) -> list[dict[str, Any]]:
        return list(self._workflows)

    def get_workflow(self, workflow_id: str) -> dict[str, Any] | None:
        return self._workflows_by_id.get(workflow_id)

    def get_experimental_options(self) -> dict[str, list[dict[str, str]]]:
        return self._experimental_options

    def get_reconstruction_config(self) -> dict[str, Any]:
        return self._reconstruction_cfg

    def get_deformation_tools(self) -> list[dict[str, Any]]:
        return list(self._deformation_tools)

    def resolve_transitive_dependencies(self, model_ids: list[str]) -> list[str]:
        """Return ordered unique list of model_ids including transitive dependencies."""
        ordered: list[str] = []
        seen: set[str] = set()

        def visit(mid: str) -> None:
            if mid in seen:
                return
            seen.add(mid)
            spec = self._models.get(mid)
            if spec:
                for dep in spec.get("dependencies", []):
                    visit(dep)
            ordered.append(mid)

        for mid in model_ids:
            visit(mid)
        return ordered


@lru_cache(maxsize=1)
def get_registry() -> ModelRegistry:
    return ModelRegistry()

"""Tests for centralized model registry, validation, and fallback MODEL_ROOT resolution."""

from __future__ import annotations

from pathlib import Path

from backend.config import resolve_model_root
from backend.model_manager.registry import ModelRegistry
from backend.model_manager.validator import ModelValidator


def test_resolve_model_root_fallback(tmp_path: Path, monkeypatch) -> None:
    # Unwritable path should cleanly fall back to project/models without crashing
    path, using_fb, hint = resolve_model_root("/proc/invalid_nonwritable_models")
    assert path.exists()
    assert using_fb is True
    assert hint is not None


def test_all_12_workflows_and_baseline_registered() -> None:
    reg = ModelRegistry()
    workflows = reg.list_workflows()
    ids = {w["id"] for w in workflows}
    expected_12 = {
        "uvfacefusion",
        "vggtface",
        "pixel3dmm_flame",
        "maxine",
        "dvlt_pixel3dmm",
        "dvlt_maxine",
        "vggt_gnm",
        "dvlt_gnm",
        "mapanything_gnm",
        "omega_pixel3dmm",
        "da3_pixel3dmm",
        "hrn_head",
    }
    assert expected_12.issubset(ids)
    assert "mediapipe_mv_fusion" in ids

    # Workflows 5-11 must be marked experimental
    for wf in workflows:
        if 5 <= int(wf["order"]) <= 11:
            assert wf["experimental"] is True


def test_transitive_dependencies_and_validator() -> None:
    reg = ModelRegistry()
    deps = reg.resolve_transitive_dependencies(["uvfacefusion"])
    assert "vggt" in deps
    assert "pixel3dmm_uv" in deps
    assert "facer" in deps
    assert deps[-1] == "uvfacefusion"

    val = ModelValidator(registry=reg)
    wf_infos, exp_opts = val.list_workflow_infos()
    assert len(wf_infos) >= 13
    assert len(exp_opts.backbones) >= 5
    assert len(exp_opts.fittings) >= 3


def test_model_lifetime_ends_before_next_factory(monkeypatch) -> None:
    import weakref

    import pytest

    from backend.config import Settings
    from backend.model_manager import loader

    monkeypatch.setattr(loader, "torch", None)
    manager = loader.GPUMemoryManager(settings=Settings(DEVICE="cpu"))

    class Model:
        pass

    references = []

    def factory(device, dtype):
        assert all(ref() is None for ref in references)
        model = Model()
        references.append(weakref.ref(model))
        return model

    def inference(model):
        temporary = Model()
        references.append(weakref.ref(temporary))
        return "CPU result"

    def failed_inference(model):
        temporary = Model()
        references.append(weakref.ref(temporary))
        raise RuntimeError("inference failed")

    def failed_factory(device, dtype):
        model = factory(device, dtype)
        assert references[-1]() is model
        raise RuntimeError("load failed")

    with manager.inference_session():
        with pytest.raises(RuntimeError, match="load failed"):
            manager.run_model("broken", failed_factory, inference)
        assert manager.run_model("first", factory, inference) == "CPU result"
        with pytest.raises(RuntimeError, match="inference failed"):
            manager.run_model("second", factory, failed_inference)
        assert manager.run_model("third", factory, inference) == "CPU result"
    assert all(ref() is None for ref in references)

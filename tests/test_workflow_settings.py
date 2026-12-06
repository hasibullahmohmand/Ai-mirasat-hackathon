"""Per-workflow settings: registry rules and API validation."""

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.reconstruction.workflow_settings import SETTINGS, resolve_settings, settings_for


def test_shared_settings_apply_to_every_model_but_not_demo():
    keys = {s["key"] for s in settings_for("hrn_head")}
    assert {"model_evidence_weight", "offset_iters", "hair_volume_iters", "cheek_jaw_narrowing_pct"} <= keys
    assert "gnm_fit_iters" not in keys  # model-specific knob for GNM workflows only
    assert settings_for("sample_demo") == []


def test_narrowing_default_and_zero_override_apply_across_full_head_workflows():
    for workflow in ("uvfacefusion", "mapanything_gnm", "custom_experimental"):
        setting = next(s for s in settings_for(workflow) if s["key"] == "cheek_jaw_narrowing_pct")
        assert setting["default"] == 0.0
        assert resolve_settings(workflow, {setting["key"]: 0}) == ({setting["key"]: 0.0}, {})


def test_values_are_clamped_and_coerced():
    geometry, model = resolve_settings(
        "vggt_gnm", {"model_evidence_weight": 9, "gnm_fit_iters": "55.4", "full_head_completion": "false"}
    )
    assert geometry == {"model_evidence_weight": 0.5, "full_head_completion": False}
    assert model == {"gnm_fit_iters": 55}


@pytest.mark.parametrize("workflow, key", [("hrn_head", "gnm_fit_iters"), ("vggt_gnm", "no_such_setting")])
def test_unknown_or_inapplicable_settings_are_rejected(workflow, key):
    with pytest.raises(ValueError):
        resolve_settings(workflow, {key: 1})


def test_defaults_lie_inside_their_ranges():
    for s in SETTINGS:
        if s.type != "bool":
            assert s.min <= s.default <= s.max, s.key


def test_api_lists_settings_and_rejects_invalid_ones():
    client = TestClient(app)
    wfs = client.get("/api/workflows").json()["workflows"]
    gnm = next(w for w in wfs if w["id"] == "vggt_gnm")
    assert any(s["key"] == "gnm_fit_iters" for s in gnm["settings"])
    r = client.post("/api/reconstruct", json={"upload_id": "x", "workflow_id": "hrn_head",
                                               "settings": {"gnm_fit_iters": 50}})
    assert r.status_code == 422

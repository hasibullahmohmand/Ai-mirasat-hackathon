"""Per-workflow tunable parameters: one declaration drives the API, the UI and validation.

Each setting has a fixed type and range. Requests are validated against this registry: unknown keys
are rejected and out-of-range values are clamped, so a UI or API client can never push a job into
an untested regime. `scope` says where the value goes:

* "geometry" -> overrides the job's `geometry` config (shared full-head stage, every model)
* "model"    -> passed as an adapter option to the model(s) of that workflow
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal


ALL = "*"
POINT_MAP_WORKFLOWS = ("vggtface", "dvlt_pixel3dmm", "vggt_gnm", "dvlt_gnm", "mapanything_gnm",
                       "omega_pixel3dmm", "da3_pixel3dmm", "custom_experimental")
GNM_WORKFLOWS = ("vggt_gnm", "dvlt_gnm", "mapanything_gnm", "custom_experimental")


@dataclass(frozen=True)
class SettingSpec:
    key: str
    type: Literal["float", "int", "bool"]
    default: float | int | bool
    scope: Literal["geometry", "model"]
    group: Literal["full_head", "model"]
    label_en: str
    label_tr: str
    help_en: str
    help_tr: str
    workflows: tuple[str, ...] = (ALL,)
    min: float | None = None
    max: float | None = None
    step: float | None = None
    exclude: tuple[str, ...] = field(default=("sample_demo",))

    def applies_to(self, workflow_id: str) -> bool:
        if workflow_id in self.exclude:
            return False
        return ALL in self.workflows or workflow_id in self.workflows

    def coerce(self, value: Any) -> float | int | bool:
        if self.type == "bool":
            if isinstance(value, str):
                return value.strip().lower() in ("1", "true", "yes", "on")
            return bool(value)
        num = float(value)
        if num != num:  # NaN
            raise ValueError(f"{self.key}: not a number")
        if self.min is not None:
            num = max(float(self.min), num)
        if self.max is not None:
            num = min(float(self.max), num)
        return int(round(num)) if self.type == "int" else num


def _geometry_default(key: str, fallback: Any) -> Any:
    try:
        from backend.model_manager.registry import get_registry

        return get_registry().get_reconstruction_config().get("geometry", {}).get(key, fallback)
    except Exception:  # pragma: no cover - config missing in minimal test envs
        return fallback


def _specs() -> list[SettingSpec]:
    return [
        # ---- shared full-head stage (every model) --------------------------------------
        SettingSpec(
            key="full_head_completion", type="bool", scope="geometry", group="full_head",
            default=bool(_geometry_default("full_head_completion", True)),
            label_en="Full-head completion", label_tr="Tam kafa tamamlama",
            help_en="Fit the HRN full-head model (ears, skull, neck) and fuse the photo texture. "
                    "Off: keep the model's own mesh.",
            help_tr="HRN tam kafa modelini (kulak, kafatası, boyun) uydur ve foto dokusunu birleştir. "
                    "Kapalı: modelin kendi ağı kullanılır.",
        ),
        SettingSpec(
            key="cheek_jaw_narrowing_pct", type="float", scope="geometry", group="full_head",
            default=float(_geometry_default("cheek_jaw_narrowing_pct", 0.0)), min=0.0, max=15.0, step=1.0,
            label_en="Cheek and jaw narrowing (%)", label_tr="Yanak ve çene daraltma (%)",
            help_en="Apply a taper to the outer cheeks and jaw after fitting to the photos. "
                    "Set to 0 for the photo-based fit alone.",
            help_tr="Fotoğraflara göre uyumdan sonra yanak ve çenenin dış hatlarını daraltır. "
                    "Yalnızca fotoğraf uyumu için 0 seçin.",
        ),
        SettingSpec(
            key="use_model_evidence", type="bool", scope="geometry", group="full_head",
            default=bool(_geometry_default("use_model_evidence", True)),
            label_en="Use model's 3D geometry", label_tr="Modelin 3B geometrisini kullan",
            help_en="Let this model's 3D output refine depth (nose projection, cheek depth). "
                    "The photos guide width and outline during fitting.",
            help_tr="Modelin 3B çıktısı derinliği (burun çıkıntısı, yanak derinliği) iyileştirsin. "
                    "Uyum sırasında genişlik ve dış hat fotoğraflara göre belirlenir.",
        ),
        SettingSpec(
            key="model_evidence_weight", type="float", scope="geometry", group="full_head",
            default=float(_geometry_default("model_evidence_weight", 0.05)), min=0.0, max=0.5, step=0.01,
            label_en="Model geometry strength", label_tr="Model geometrisi gücü",
            help_en="How strongly the model's depth pulls the fitted face (0 = photos only). "
                    "Benchmarked default: 0.05.",
            help_tr="Modelin derinliğinin yüzü ne kadar çektiği (0 = yalnızca fotoğraflar). "
                    "Test edilmiş varsayılan: 0.05.",
        ),
        SettingSpec(
            key="offset_iters", type="int", scope="geometry", group="full_head",
            default=int(_geometry_default("offset_iters", 400)), min=0, max=1000, step=50,
            label_en="Detail refinement steps", label_tr="Detay iyileştirme adımı",
            help_en="Free-form surface refinement after the statistical fit (nose detail). "
                    "More = finer but slower; 0 disables.",
            help_tr="İstatistiksel uyumdan sonra serbest yüzey iyileştirme (burun detayı). "
                    "Fazlası daha ince ama yavaş; 0 kapatır.",
        ),
        SettingSpec(
            key="hair_volume_iters", type="int", scope="geometry", group="full_head",
            default=int(_geometry_default("hair_volume_iters", 250)), min=0, max=600, step=50,
            label_en="Hair volume steps", label_tr="Saç hacmi adımı",
            help_en="Fit an estimated hair volume to the hair silhouette. 0 disables (bald scalp).",
            help_tr="Saç siluetine tahmini saç hacmi uydur. 0 kapatır (saçsız kafa derisi).",
        ),
        # ---- model-specific ---------------------------------------------------------------
        SettingSpec(
            key="pointmap_conf_percentile", type="float", scope="model", group="model",
            workflows=POINT_MAP_WORKFLOWS, default=20.0, min=0.0, max=80.0, step=5.0,
            label_en="Point-map confidence cutoff (%)", label_tr="Nokta haritası güven eşiği (%)",
            help_en="Discard this share of the least-confident 3D points predicted by the backbone. "
                    "Higher = cleaner but sparser.",
            help_tr="Omurga modelinin en az güvenilir 3B noktalarının bu yüzdesini at. "
                    "Yüksek = daha temiz ama seyrek.",
        ),
        SettingSpec(
            key="gnm_fit_iters", type="int", scope="model", group="model",
            workflows=GNM_WORKFLOWS, default=90, min=20, max=300, step=10,
            label_en="GNM fitting iterations", label_tr="GNM uydurma iterasyonu",
            help_en="Optimisation steps when fitting the GNM head to the point cloud.",
            help_tr="GNM kafasını nokta bulutuna uydururken optimizasyon adımı.",
        ),
        SettingSpec(
            key="vggtface_visibility_percentile", type="float", scope="model", group="model",
            workflows=("vggtface",), default=70.0, min=40.0, max=95.0, step=5.0,
            label_en="Per-view visibility cutoff (%)", label_tr="Görünüm başına görünürlük eşiği (%)",
            help_en="Vertices whose nearest point-map support is beyond this percentile are treated as "
                    "not visible in that view. Lower = stricter.",
            help_tr="En yakın nokta desteği bu yüzdeliğin ötesindeki köşeler o görünümde görünmez "
                    "sayılır. Düşük = daha katı.",
        ),
        SettingSpec(
            key="rdf_conf_percentile", type="float", scope="model", group="model",
            workflows=("flame_realdenseface",), default=35.0, min=0.0, max=80.0, step=5.0,
            label_en="Dense landmark confidence cutoff (%)", label_tr="Yoğun nokta güven eşiği (%)",
            help_en="Discard this share of RealDenseFace's least-confident dense correspondences.",
            help_tr="RealDenseFace'in en az güvenilir yoğun eşleşmelerinin bu yüzdesini at.",
        ),
    ]


SETTINGS: tuple[SettingSpec, ...] = tuple(_specs())
_BY_KEY = {s.key: s for s in SETTINGS}


def settings_for(workflow_id: str) -> list[dict[str, Any]]:
    """Public descriptions (for the API/UI) of the settings that apply to a workflow."""
    out = []
    for s in SETTINGS:
        if s.applies_to(workflow_id):
            d = asdict(s)
            d.pop("workflows"), d.pop("exclude")
            out.append(d)
    return out


def resolve_settings(workflow_id: str, overrides: dict[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate overrides -> (geometry overrides, model options). Raises ValueError on unknown keys."""
    geometry: dict[str, Any] = {}
    model: dict[str, Any] = {}
    for key, value in (overrides or {}).items():
        spec = _BY_KEY.get(key)
        if spec is None or not spec.applies_to(workflow_id):
            raise ValueError(f"Setting '{key}' does not exist for workflow '{workflow_id}'.")
        (geometry if spec.scope == "geometry" else model)[key] = spec.coerce(value)
    return geometry, model

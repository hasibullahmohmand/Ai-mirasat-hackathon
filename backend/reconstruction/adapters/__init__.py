"""Reconstruction model adapters (built-in photometric + all 11 external AI model adapters)."""

from backend.reconstruction.adapters.da3 import DA3Adapter
from backend.reconstruction.adapters.dvlt import DVLTAdapter
from backend.reconstruction.adapters.gnm import GNMAdapter
from backend.reconstruction.adapters.hrn_head import HRNHeadAdapter
from backend.reconstruction.adapters.mapanything import MapAnythingAdapter
from backend.reconstruction.adapters.maxine import MaxineAdapter
from backend.reconstruction.adapters.mediapipe_mv import MediaPipeMultiViewAdapter
from backend.reconstruction.adapters.mv_hrn import MVHRNAdapter
from backend.reconstruction.adapters.pixel3dmm import Pixel3DMMAdapter
from backend.reconstruction.adapters.realdenseface import RealDenseFaceAdapter
from backend.reconstruction.adapters.topos import TOPOSAdapter
from backend.reconstruction.adapters.uvfacefusion import UVFaceFusionAdapter
from backend.reconstruction.adapters.vggt import VGGTAdapter
from backend.reconstruction.adapters.vggt_omega import VGGTOmegaAdapter
from backend.reconstruction.adapters.vggtface import VGGTFaceAdapter

ADAPTER_CLASSES = {
    "mediapipe_mv": MediaPipeMultiViewAdapter,
    "uvfacefusion": UVFaceFusionAdapter,
    "vggtface": VGGTFaceAdapter,
    "pixel3dmm": Pixel3DMMAdapter,
    "pixel3dmm_uv": Pixel3DMMAdapter,
    "maxine": MaxineAdapter,
    "vggt": VGGTAdapter,
    "dvlt": DVLTAdapter,
    "gnm": GNMAdapter,
    "mapanything": MapAnythingAdapter,
    "vggt_omega": VGGTOmegaAdapter,
    "da3": DA3Adapter,
    "hrn_head": HRNHeadAdapter,
    "mv_hrn": MVHRNAdapter,
    "realdenseface": RealDenseFaceAdapter,
    "topos": TOPOSAdapter,
}

__all__ = [
    "ADAPTER_CLASSES",
    "MediaPipeMultiViewAdapter",
    "UVFaceFusionAdapter",
    "VGGTFaceAdapter",
    "Pixel3DMMAdapter",
    "MaxineAdapter",
    "VGGTAdapter",
    "DVLTAdapter",
    "GNMAdapter",
    "MapAnythingAdapter",
    "VGGTOmegaAdapter",
    "DA3Adapter",
    "HRNHeadAdapter",
    "MVHRNAdapter",
    "RealDenseFaceAdapter",
    "TOPOSAdapter",
]

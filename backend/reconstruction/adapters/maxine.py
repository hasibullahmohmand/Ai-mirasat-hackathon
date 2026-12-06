"""NVIDIA Maxine AR SDK fast facial mesh reconstruction adapter."""

from backend.reconstruction.adapters._third_party import ExternalModelAdapterBase


class MaxineAdapter(ExternalModelAdapterBase):
    model_id = "maxine"
    display_name = "NVIDIA Maxine AR Face Mesh"
    third_party_folder = "maxine"
    entrypoint_module = "nvar_face_mesh"
    default_topology_id = "maxine_face"

"""Depth Anything 3 + Pixel3DMM lightweight hybrid workflow."""

from backend.reconstruction.workflows import HybridBackboneFittingWorkflow


class DA3Pixel3DMMWorkflow(HybridBackboneFittingWorkflow):
    workflow_id = "da3_pixel3dmm"
    workflow_name = "Depth Anything 3 + Pixel3DMM"
    backbone_id = "da3"
    fitting_id = "pixel3dmm_uv"

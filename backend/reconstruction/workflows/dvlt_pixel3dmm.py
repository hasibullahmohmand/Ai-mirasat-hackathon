"""DVLT + Pixel3DMM experimental hybrid workflow."""

from backend.reconstruction.workflows import HybridBackboneFittingWorkflow


class DVLTPixel3DMMWorkflow(HybridBackboneFittingWorkflow):
    workflow_id = "dvlt_pixel3dmm"
    workflow_name = "DVLT + Pixel3DMM"
    backbone_id = "dvlt"
    fitting_id = "pixel3dmm_uv"

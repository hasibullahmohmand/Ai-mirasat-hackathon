"""VGGT-Omega + Pixel3DMM experimental hybrid workflow."""

from backend.reconstruction.workflows import HybridBackboneFittingWorkflow


class OmegaPixel3DMMWorkflow(HybridBackboneFittingWorkflow):
    workflow_id = "omega_pixel3dmm"
    workflow_name = "VGGT-Omega + Pixel3DMM"
    backbone_id = "vggt_omega"
    fitting_id = "pixel3dmm_uv"

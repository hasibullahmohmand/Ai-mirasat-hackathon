"""VGGT + GNM Head experimental hybrid workflow."""

from backend.reconstruction.workflows import HybridBackboneFittingWorkflow


class VGGTGNMWorkflow(HybridBackboneFittingWorkflow):
    workflow_id = "vggt_gnm"
    workflow_name = "VGGT + GNM Head"
    backbone_id = "vggt"
    fitting_id = "gnm"

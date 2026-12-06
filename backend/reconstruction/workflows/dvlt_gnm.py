"""DVLT + GNM Head experimental hybrid workflow."""

from backend.reconstruction.workflows import HybridBackboneFittingWorkflow


class DVLTGNMWorkflow(HybridBackboneFittingWorkflow):
    workflow_id = "dvlt_gnm"
    workflow_name = "DVLT + GNM Head"
    backbone_id = "dvlt"
    fitting_id = "gnm"

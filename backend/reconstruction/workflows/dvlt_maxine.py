"""DVLT + Maxine experimental hybrid workflow."""

from backend.reconstruction.workflows import HybridBackboneFittingWorkflow


class DVLTMaxineWorkflow(HybridBackboneFittingWorkflow):
    workflow_id = "dvlt_maxine"
    workflow_name = "DVLT + Maxine"
    backbone_id = "dvlt"
    fitting_id = "maxine"

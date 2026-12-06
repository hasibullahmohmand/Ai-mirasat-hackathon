"""MapAnything + GNM Head metric-scale hybrid workflow."""

from backend.reconstruction.workflows import HybridBackboneFittingWorkflow


class MapAnythingGNMWorkflow(HybridBackboneFittingWorkflow):
    workflow_id = "mapanything_gnm"
    workflow_name = "MapAnything + GNM Head"
    backbone_id = "mapanything"
    fitting_id = "gnm"

from mmengine.registry import METRICS

from drivelab.evaluation.detection_metric import EgoNuScenesMetric as BaseDetectionMetric


@METRICS.register_module()
class EgoNuScenesMetric(BaseDetectionMetric):
    """Project entry point for the shared nuScenes evaluator."""

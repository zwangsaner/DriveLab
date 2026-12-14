from mmengine.registry import METRICS

from drivelab.evaluation.map_metric import VectorMapMetric as BaseMapMetric

from ..datasets.map_data import LoadNuScenesMapVectors


@METRICS.register_module()
class VectorMapMetric(BaseMapMetric):
    target_type = LoadNuScenesMapVectors

from drivelab.evaluation.map_metric import VectorMapMetric as BaseMapMetric

from ..datasets.map_data import LoadNuScenesMapVectors


class VectorMapMetric(BaseMapMetric):
    target_type = LoadNuScenesMapVectors

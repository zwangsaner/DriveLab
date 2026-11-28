# Copyright (c) OpenMMLab. All rights reserved.
"""BEVFormer and PointPillars for multi-task BEV perception."""

# pytest may load this initializer as a top-level package below the projects
# namespace. Always register components under their canonical module names.
from projects.bevformer_pillars.datasets.map_data import (
    LoadNuScenesMapVectors,
    PackMapDetInputs,
)
from projects.bevformer_pillars.datasets.nuscenes import (
    SceneSequentialSampler,
    TemporalDet3DDataPreprocessor,
    TemporalNuScenesDataset,
)
from projects.bevformer_pillars.datasets.occ_data import LoadOcc3D
from projects.bevformer_pillars.datasets.transforms import (
    FilterLidarRange,
    LoadAlignedLidarSweeps,
    LoadCroppedMultiViewImages,
    LoadFullFrameMultiViewImages,
    RandomLateralFlip,
    RandomPointThinning,
    ToKeyEgo,
)
from projects.bevformer_pillars.engine import task_runner as _task_runner  # noqa: F401 (register the runner)
from projects.bevformer_pillars.evaluation.detection_metric import EgoNuScenesMetric
from projects.bevformer_pillars.evaluation.map_metric import VectorMapMetric
from projects.bevformer_pillars.evaluation.occ_metric import Occ3DMetric
from projects.bevformer_pillars.models.detector import BEVFormerPillarFusion
from projects.bevformer_pillars.models.encoders.pillar import PointToPillars
from projects.bevformer_pillars.models.encoders.view_transform import (
    SingleFrameBEVFormer,
    TemporalBEVFormer,
)
from projects.bevformer_pillars.models.heads.detection_head import (
    AlignedTransFusionBBoxCoder,
    AlignedTransFusionHead,
)
from projects.bevformer_pillars.models.heads.map_head import MapTRv2Head
from projects.bevformer_pillars.models.heads.occ_head import FlashOCCHead2D
from projects.bevformer_pillars.models.temporal_detector import (
    TemporalBEVFormerPillarFusion,
)

__all__ = [
    "AlignedTransFusionBBoxCoder",
    "AlignedTransFusionHead",
    "BEVFormerPillarFusion",
    "EgoNuScenesMetric",
    "ToKeyEgo",
    "FilterLidarRange",
    "LoadAlignedLidarSweeps",
    "LoadCroppedMultiViewImages",
    "LoadFullFrameMultiViewImages",
    "PointToPillars",
    "SingleFrameBEVFormer",
    "TemporalBEVFormer",
    "TemporalBEVFormerPillarFusion",
    "TemporalDet3DDataPreprocessor",
    "TemporalNuScenesDataset",
    "SceneSequentialSampler",
    "MapTRv2Head",
    "LoadNuScenesMapVectors",
    "PackMapDetInputs",
    "VectorMapMetric",
    "RandomLateralFlip",
    "RandomPointThinning",
    "FlashOCCHead2D",
    "LoadOcc3D",
    "Occ3DMetric",
]

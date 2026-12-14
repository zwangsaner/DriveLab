# Copyright (c) OpenMMLab. All rights reserved.
"""BEVFormer and PointPillars for multi-task BEV perception."""

from .datasets.map_data import (
    LoadNuScenesMapVectors,
    PackMapDetInputs,
)
from .datasets.nuscenes import (
    SceneSequentialSampler,
    TemporalDet3DDataPreprocessor,
    TemporalNuScenesDataset,
)
from .datasets.occ_data import LoadOcc3D
from .datasets.transforms import (
    CropMultiViewImages,
    FilterLidarRange,
    FormatMultiViewImages,
    LoadAlignedLidarSweeps,
    LoadCroppedMultiViewImages,
    LoadFullFrameMultiViewImages,
    LoadMultiViewImages,
    MultiViewColorJitter,
    RandomImageFlip,
    RandomLateralFlip,
    RandomPointThinning,
    ResizeCropMultiViewImages,
    ResizeMultiViewImages,
    ToKeyEgo,
)
from .engine import task_runner as _task_runner  # noqa: F401 (register the runner)
from .engine.trackio_hook import TrackioHook
from .evaluation.detection_metric import EgoNuScenesMetric
from .evaluation.map_metric import VectorMapMetric
from .evaluation.occ_metric import Occ3DMetric
from .models.detector import BEVFormerPillarFusion
from .models.encoders.dla import DLA34
from .models.encoders.image_fpn import GeneralizedLSSFPN
from .models.encoders.pillar import PointToPillars
from .models.encoders.view_transform import (
    SingleFrameBEVFormer,
    TemporalBEVFormer,
    TemporalBEVFormerV2,
)
from .models.fusion import ConvFuser
from .models.heads.detection_head import (
    AlignedTransFusionBBoxCoder,
    AlignedTransFusionHead,
)
from .models.heads.map_head import MapTRv2Head
from .models.heads.occ_head import FlashOCCHead2D
from .models.heads.perspective_head import Perspective3DHead
from .models.heads.sparse_depth_head import SparseCameraDepthHead
from .models.heads.transfusion_decoder import TransformerDecoderLayer
from .models.temporal_detector import (
    TemporalBEVFormerPillarFusion,
)

__all__ = [
    "AlignedTransFusionBBoxCoder",
    "AlignedTransFusionHead",
    "BEVFormerPillarFusion",
    "ConvFuser",
    "CropMultiViewImages",
    "DLA34",
    "EgoNuScenesMetric",
    "GeneralizedLSSFPN",
    "ToKeyEgo",
    "FilterLidarRange",
    "FormatMultiViewImages",
    "LoadAlignedLidarSweeps",
    "LoadCroppedMultiViewImages",
    "LoadFullFrameMultiViewImages",
    "LoadMultiViewImages",
    "MultiViewColorJitter",
    "PointToPillars",
    "Perspective3DHead",
    "SparseCameraDepthHead",
    "SingleFrameBEVFormer",
    "TemporalBEVFormer",
    "TemporalBEVFormerV2",
    "TemporalBEVFormerPillarFusion",
    "TemporalDet3DDataPreprocessor",
    "TemporalNuScenesDataset",
    "TrackioHook",
    "TransformerDecoderLayer",
    "SceneSequentialSampler",
    "MapTRv2Head",
    "LoadNuScenesMapVectors",
    "PackMapDetInputs",
    "VectorMapMetric",
    "RandomImageFlip",
    "RandomLateralFlip",
    "RandomPointThinning",
    "ResizeCropMultiViewImages",
    "ResizeMultiViewImages",
    "FlashOCCHead2D",
    "LoadOcc3D",
    "Occ3DMetric",
]

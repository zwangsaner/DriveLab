# Copyright (c) OpenMMLab. All rights reserved.
# ruff: noqa: F403, F405
from mmengine.config import read_base
from projects.bevformer_pillars.datasets.map_data import PackMapDetInputs
from projects.bevformer_pillars.datasets.nuscenes import (
    SceneSequentialSampler,
    TemporalDet3DDataPreprocessor,
    TemporalNuScenesDataset,
)
from projects.bevformer_pillars.models.encoders.view_transform import (
    TemporalBEVFormer,
)
from projects.bevformer_pillars.models.temporal_detector import (
    TemporalBEVFormerPillarFusion,
)

with read_base():
    from ..engine.config import with_cbgs_dataset
    from .bevformer_pillars_r50_nuscenes_single_scale import *

model = dict(
    model,
    type=TemporalBEVFormerPillarFusion,
    view_transform=dict(model["view_transform"], type=TemporalBEVFormer),
    data_preprocessor=dict(model["data_preprocessor"], type=TemporalDet3DDataPreprocessor),
)

# Shuffled anchors carry exactly one predecessor's cameras and calibration.
# The normal pipeline supplies all three targets for the current frame only.
history_pipeline = [
    train_pipeline[0],
    to_key_ego,
    dict(
        type=PackMapDetInputs,
        keys=["img"],
        meta_keys=(*meta_keys, "scene_token"),
    ),
]
_temporal_dataset = dict(type=TemporalNuScenesDataset, metadata_version=nuscenes_version)
dataset = dict(dataset, **_temporal_dataset)
train_dataloader = with_cbgs_dataset(
    train_dataloader,
    history_pipeline=history_pipeline,
    **_temporal_dataset,
)
val_dataloader = dict(
    val_dataloader,
    dataset=dict(val_dataloader["dataset"], **_temporal_dataset),
    sampler=dict(type=SceneSequentialSampler),
)
test_dataloader = val_dataloader
del _temporal_dataset, with_cbgs_dataset

work_dir = "./work_dirs/bevformer_pillars_r50_nuscenes_temporal"

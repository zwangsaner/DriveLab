# Copyright (c) OpenMMLab. All rights reserved.
# ruff: noqa: F403, F405
from copy import deepcopy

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
    from .bevformer_pillars_r50_nuscenes_single_scale import *

model = deepcopy(model)
model["type"] = TemporalBEVFormerPillarFusion
model["view_transform"]["type"] = TemporalBEVFormer
model["data_preprocessor"]["type"] = TemporalDet3DDataPreprocessor

# Shuffled anchors carry exactly one predecessor's cameras and calibration.
# The normal pipeline supplies all three targets for the current frame only.
history_pipeline = [
    deepcopy(train_pipeline[0]),
    deepcopy(to_key_ego),
    dict(
        type=PackMapDetInputs,
        keys=["img"],
        meta_keys=(*meta_keys, "scene_token"),
    ),
]
dataset = dict(dataset, type=TemporalNuScenesDataset, metadata_version=nuscenes_version)
train_dataloader = deepcopy(train_dataloader)
train_dataloader["dataset"]["dataset"].update(
    type=TemporalNuScenesDataset,
    metadata_version=nuscenes_version,
    history_pipeline=history_pipeline,
)
val_dataloader = deepcopy(val_dataloader)
val_dataloader["dataset"].update(
    type=TemporalNuScenesDataset, metadata_version=nuscenes_version
)
val_dataloader["sampler"] = dict(type=SceneSequentialSampler)
test_dataloader = val_dataloader

work_dir = "./work_dirs/bevformer_pillars_r50_nuscenes_temporal"

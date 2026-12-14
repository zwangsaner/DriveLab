# Copyright (c) OpenMMLab. All rights reserved.
from mmengine.config import read_base

from mmdet3d.datasets.transforms import Pack3DDetInputs
from projects.bevformer_pillars.datasets.nuscenes import (
    SceneSequentialSampler,
    TemporalDet3DDataPreprocessor,
    TemporalNuScenesDataset,
)
from projects.bevformer_pillars.models.encoders.view_transform import (
    TemporalBEVFormerV2,
)
from projects.bevformer_pillars.models.temporal_detector import (
    TemporalBEVFormerPillarFusion,
)

with read_base():
    from ._base_.nuscenes_data import (
        dataset,
        meta_keys,
        nuscenes_version,
        to_key_ego,
        train_image_transforms,
    )
    from .bevformer_pillars_r50_nuscenes_single_scale import (
        bbox_voxel_size,
        bev_grid_range,
        bev_resolution,
        bev_shape,
        default_hooks,
        default_scope,
        env_cfg,
        flashocc_head,
        grid_size,
        load_from,
        log_level,
        log_processor,
        model,
        occ_evaluator,
        occ_target,
        optim_wrapper,
        param_scheduler,
        pillar_grid_range,
        pillar_size,
        point_cloud_range,
        pretrained_checkpoints,
        resolved_bev_grid_inputs,
        resume,
        runner_type,
        test_cfg,
        test_evaluator,
        test_pipeline,
        train_cfg,
        train_dataloader,
        train_pipeline,
        val_cfg,
        val_dataloader,
        val_evaluator,
        validate_bev_grid,
        visualizer,
        voxel_size,
    )

history_stride = 4  # nuScenes keyframes are sampled at 2 Hz.
model = dict(
    model,
    type=TemporalBEVFormerPillarFusion,
    view_transform=dict(model["view_transform"], type=TemporalBEVFormerV2),
    data_preprocessor=dict(model["data_preprocessor"], _scope_="mmengine", type=TemporalDet3DDataPreprocessor),
    history_stride=history_stride,
)

# Shuffled anchors carry the sampled history frame's cameras and calibration.
# The normal pipeline supplies all three targets for the current frame only.
history_pipeline = [
    *train_image_transforms,
    to_key_ego,
    dict(
        _scope_="mmdet3d",
        type=Pack3DDetInputs,
        keys=["img"],
        meta_keys=(*meta_keys, "scene_token"),
    ),
]
dataset = dict(
    dataset,
    _scope_="mmengine",
    type=TemporalNuScenesDataset,
    metadata_version=nuscenes_version,
    history_stride=history_stride,
)
train_dataloader = dict(
    train_dataloader,
    dataset=dict(
        train_dataloader["dataset"],
        dataset=dict(
            train_dataloader["dataset"]["dataset"],
            _scope_="mmengine",
            type=TemporalNuScenesDataset,
            metadata_version=nuscenes_version,
            history_stride=history_stride,
            history_pipeline=history_pipeline,
        ),
    ),
)
val_dataloader = dict(
    val_dataloader,
    dataset=dict(
        val_dataloader["dataset"],
        _scope_="mmengine",
        type=TemporalNuScenesDataset,
        metadata_version=nuscenes_version,
        history_stride=history_stride,
    ),
    sampler=dict(type=SceneSequentialSampler),
)
test_dataloader = val_dataloader

work_dir = "./work_dirs/bevformerv2_pillars_r50_nuscenes_temporal"

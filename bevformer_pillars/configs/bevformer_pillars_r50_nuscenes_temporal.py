# Copyright (c) OpenMMLab. All rights reserved.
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
    from ._base_.nuscenes_data import (
        dataset,
        load_train_images,
        meta_keys,
        nuscenes_version,
        to_key_ego,
    )
    from .bevformer_pillars_r50_nuscenes_single_scale import (
        bbox_voxel_size,
        bev_grid_range,
        bev_resolution,
        bev_shape,
        default_hooks,
        default_scope,
        enable_occ,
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
        pretrained,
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

model = dict(
    model,
    type=TemporalBEVFormerPillarFusion,
    view_transform=dict(model["view_transform"], type=TemporalBEVFormer),
    data_preprocessor=dict(model["data_preprocessor"], type=TemporalDet3DDataPreprocessor),
)

# Shuffled anchors carry exactly one predecessor's cameras and calibration.
# The normal pipeline supplies all three targets for the current frame only.
history_pipeline = [
    load_train_images,
    to_key_ego,
    dict(
        type=PackMapDetInputs,
        keys=["img"],
        meta_keys=(*meta_keys, "scene_token"),
    ),
]
dataset = dict(dataset, type=TemporalNuScenesDataset, metadata_version=nuscenes_version)
train_dataloader = dict(
    train_dataloader,
    dataset=dict(
        train_dataloader["dataset"],
        dataset=dict(
            train_dataloader["dataset"]["dataset"],
            type=TemporalNuScenesDataset,
            metadata_version=nuscenes_version,
            history_pipeline=history_pipeline,
        ),
    ),
)
val_dataloader = dict(
    val_dataloader,
    dataset=dict(val_dataloader["dataset"], type=TemporalNuScenesDataset, metadata_version=nuscenes_version),
    sampler=dict(type=SceneSequentialSampler),
)
test_dataloader = val_dataloader

work_dir = "./work_dirs/bevformer_pillars_r50_nuscenes_temporal"

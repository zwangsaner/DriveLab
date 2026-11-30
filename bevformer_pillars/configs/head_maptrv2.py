# Copyright (c) OpenMMLab. All rights reserved.
from mmengine.config import read_base
from projects.bevformer_pillars.models.heads.map_head import MapTRv2Head

with read_base():
    from ._base_.bevformer_pillars import model, pretrained, pretrained_checkpoints
    from ._base_.nuscenes_data import (
        map_evaluator,
        map_target,
        pack_sensor_inputs,
        sensor_dataset,
        sensor_train_dataloader,
        sensor_transforms,
        sensor_val_dataloader,
        test_pipeline,
    )
    from ._base_.runtime import (
        default_hooks,
        default_scope,
        env_cfg,
        load_from,
        log_level,
        log_processor,
        optim_wrapper,
        param_scheduler,
        resume,
        runner_type,
        test_cfg,
        train_cfg,
        val_cfg,
        visualizer,
    )
    from .bev_grid import (
        bbox_voxel_size,
        bev_grid_range,
        bev_resolution,
        bev_shape,
        grid_size,
        map_classes,
        map_num_points,
        pillar_grid_range,
        pillar_size,
        point_cloud_range,
        resolved_bev_grid_inputs,
        validate_bev_grid,
        voxel_size,
    )

maptr_head = dict(
    type=MapTRv2Head,
    in_channels=512,
    point_cloud_range=point_cloud_range,
    bev_grid_range=bev_grid_range,
    num_classes=len(map_classes),
    num_points=map_num_points,
    num_one2one=50,
    num_one2many=100,
    k_one2many=2,
    embed_dims=128,
    num_heads=8,
    num_layers=3,
    bev_seg_weight=1.0,
)

model = dict(model, bbox_head=None, map_head=maptr_head, occ_head=None)
dataset = sensor_dataset
train_pipeline = [*sensor_transforms, map_target, pack_sensor_inputs]
train_dataloader = dict(
    sensor_train_dataloader,
    dataset=dict(sensor_train_dataloader["dataset"], pipeline=train_pipeline),
)
val_dataloader = sensor_val_dataloader
test_dataloader = val_dataloader
val_evaluator = [map_evaluator]
test_evaluator = val_evaluator

work_dir = "./work_dirs/bevformer_pillars_r50_nuscenes_map"

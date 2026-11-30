# Copyright (c) OpenMMLab. All rights reserved.
from mmengine.config import read_base
from torch.nn import Identity

with read_base():
    from ._base_.bevformer_pillars import bev_channels
    from ._base_.nuscenes_data import detection_transforms, map_target, pack_detection_inputs
    from .bevformer_pillars_r50_nuscenes import (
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
        test_dataloader,
        test_pipeline,
        train_cfg,
        train_dataloader,
        val_cfg,
        val_dataloader,
        val_evaluator,
        validate_bev_grid,
        visualizer,
        voxel_size,
    )

flashocc_head = dict(flashocc_head, in_channels=bev_channels)
model = dict(
    model,
    img_backbone=dict(model["img_backbone"], init_cfg=None),
    camera_pretrained=dict(model["camera_pretrained"], checkpoint=pretrained_checkpoints["camera"]["bevformer_tiny"]),
    lidar_pretrained=dict(model["lidar_pretrained"], checkpoint=pretrained_checkpoints["lidar"]),
    pts_backbone=dict(
        model["pts_backbone"],
        out_channels=[bev_channels],
        layer_strides=[1],
        layer_nums=[1],  # one extra convolution after the stage's first layer
    ),
    pts_neck=dict(type=Identity),
    bbox_head=dict(model["bbox_head"], in_channels=bev_channels) if model.get("bbox_head") is not None else None,
    map_head=dict(model["map_head"], in_channels=bev_channels) if model.get("map_head") is not None else None,
    occ_head=flashocc_head,
)

# Standalone dataset tools also use the enabled occupancy target.
occ_target = dict(
    occ_target,
    num_z=flashocc_head.get("num_z", 16),
    roi_xy=flashocc_head.get("roi_xy"),
    output_resolution=flashocc_head.get("output_resolution"),
    bev_shape=model["view_transform"]["bev_shape"],
    bev_grid_range=model["view_transform"]["point_cloud_range"],
)
occ_evaluator = dict(occ_evaluator, target=occ_target, num_classes=flashocc_head.get("num_classes", 18))
train_pipeline = [*detection_transforms, map_target, occ_target, pack_detection_inputs]
train_dataloader = dict(
    train_dataloader,
    dataset=dict(
        train_dataloader["dataset"],
        dataset=dict(train_dataloader["dataset"]["dataset"], pipeline=train_pipeline),
    ),
)
val_evaluator = [*val_evaluator, occ_evaluator]
test_evaluator = val_evaluator

work_dir = "./work_dirs/bevformer_pillars_r50_nuscenes_single_scale"

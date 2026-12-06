# Copyright (c) OpenMMLab. All rights reserved.
from mmengine.config import read_base
from torch.nn import Identity

with read_base():
    from ._base_.bevformer_pillars import bev_channels, pretrained_checkpoints
    from ._base_.nuscenes_data import (
        detection_transforms,
        map_target,
        occ_evaluator,
        occ_target,
        pack_detection_inputs,
        test_dataloader,
        test_pipeline,
        train_dataloader,
        val_dataloader,
        val_evaluator,
    )

    # MMEngine reads these fields from the loaded config.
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

    # BEVTaskRunner uses these fields to validate the grid and apply overrides.
    from .bev_grid import (
        bbox_voxel_size,
        bev_grid_range,
        bev_resolution,
        bev_shape,
        grid_size,
        pillar_grid_range,
        pillar_size,
        point_cloud_range,
        resolved_bev_grid_inputs,
        validate_bev_grid,
        voxel_size,
    )
    from .bevformer_pillars_r50_nuscenes import flashocc_head, model

flashocc_head = dict(flashocc_head, in_channels=bev_channels)
model = dict(
    model,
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

work_dir = "./work_dirs/bevformerv2_pillars_dla34_nuscenes_single_scale"

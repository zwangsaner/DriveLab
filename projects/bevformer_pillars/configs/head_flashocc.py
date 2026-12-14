# Copyright (c) OpenMMLab. All rights reserved.
from mmengine.config import read_base

from projects.bevformer_pillars.models.heads.occ_head import FlashOCCHead2D

with read_base():
    from ._base_.bevformer_pillars import model, pretrained_checkpoints
    from ._base_.nuscenes_data import (
        occ_evaluator,
        occ_target,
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
        pillar_grid_range,
        pillar_size,
        point_cloud_range,
        resolved_bev_grid_inputs,
        validate_bev_grid,
        voxel_size,
    )

flashocc_head = dict(
    type=FlashOCCHead2D,
    in_channels=model["fusion_layer"]["out_channels"],
    hidden_channels=256,
    num_z=16,
    num_classes=18,
    loss_weight=1.0,
    bev_grid_range=bev_grid_range,
    bev_shape=bev_shape,
    output_resolution=0.1,  # metres per output cell along X and Y
    conv_before_resize=True,
    # Key ego +x is forward and +y is left.
    roi_xy=(-10.0, -10.0, 30.0, 10.0),
)

model = dict(
    model,
    camera_pretrained=dict(checkpoint=pretrained_checkpoints["camera"]["bevformer_tiny"]),
    lidar_pretrained=dict(checkpoint=pretrained_checkpoints["lidar"]),
    occ_head=flashocc_head,
)
dataset = sensor_dataset
occ_target = dict(
    occ_target,
    num_z=flashocc_head["num_z"],
    roi_xy=flashocc_head["roi_xy"],
    output_resolution=flashocc_head["output_resolution"],
)
occ_evaluator = dict(occ_evaluator, target=occ_target, num_classes=flashocc_head["num_classes"])
train_pipeline = [*sensor_transforms, occ_target, pack_sensor_inputs]
train_dataloader = dict(
    sensor_train_dataloader,
    dataset=dict(sensor_train_dataloader["dataset"], pipeline=train_pipeline),
)
val_dataloader = sensor_val_dataloader
test_dataloader = val_dataloader
val_evaluator = [occ_evaluator]
test_evaluator = val_evaluator

work_dir = "./work_dirs/bevformerv2_pillars_r50_nuscenes_occupancy"

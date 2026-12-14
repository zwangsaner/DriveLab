# Copyright (c) OpenMMLab. All rights reserved.
from os import getenv

from mmengine.config import read_base

from projects.bevformer_pillars.datasets.occ_data import LoadPanoBenchNuScenes
from projects.bevformer_pillars.datasets.transforms import FilterLidarRange
from projects.bevformer_pillars.evaluation.occ_metric import Occ3DMetric

with read_base():
    from ._base_.nuscenes_data import (
        bbox_evaluator,
        detection_transforms,
        map_evaluator,
        map_target,
        pack_detection_inputs,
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
        test_pipeline,
        train_cfg,
        train_dataloader,
        val_cfg,
        val_dataloader,
        validate_bev_grid,
        visualizer,
        voxel_size,
    )

# Each tuple lists original PanoBench-nuScenes semantic IDs for one output class.
occ_class_groups = (
    ("free", (0,)),
    ("motor_vehicle", (4, 3, 5, 9, 10)),
    ("pedestrian", (7,)),
    ("two_wheeler", (2, 6)),
    ("traffic_obstacle", (1, 8)),
    ("drivable_surface", (11,)),
    ("sidewalk", (13,)),
    ("other_ground", (12, 14)),
    ("static_obstacle", (15, 16)),
)

flashocc_head = dict(
    flashocc_head,
    hidden_channels=64,
    roi_xy=(-10.2, -10.2, 30.0, 10.2),  # whole 0.6 m BEV cells, in (xmin, ymin, xmax, ymax) order
    output_resolution=0.2,
    upsample_aligned_roi=True,
    num_z=32,
    z_range=(-2.0, 4.4),
    num_classes=len(occ_class_groups),
    free_class=0,
)

# Cover both tasks' height ranges in the shared sensor grid. The box head
# retains the nuScenes range inherited from the single-scale config.
sensor_z_range = (
    min(point_cloud_range[2], flashocc_head["z_range"][0]),
    max(point_cloud_range[5], flashocc_head["z_range"][1]),
)
sensor_range = point_cloud_range.copy()
sensor_grid_range = bev_grid_range.copy()
sensor_range[2::3] = sensor_grid_range[2::3] = sensor_z_range
flashocc_head = dict(flashocc_head, bev_grid_range=sensor_grid_range)
model = dict(
    model,
    view_transform=dict(model["view_transform"], point_cloud_range=sensor_grid_range),
    pillar_layer=dict(model["pillar_layer"], point_cloud_range=sensor_grid_range, valid_range=sensor_range),
    pts_voxel_encoder=dict(
        model["pts_voxel_encoder"],
        point_cloud_range=sensor_grid_range,
        voxel_size=[*pillar_size, round(sensor_z_range[1] - sensor_z_range[0], 12)],
    ),
    occ_head=flashocc_head,
)

occ_target = dict(
    type=LoadPanoBenchNuScenes,
    class_groups=occ_class_groups,
    occ_root=getenv("PANOBENCH_OCC_ROOT", "data/canonical_occ/panobench_nuscenes/vs_0.2"),
    bev_grid_range=sensor_grid_range,
    bev_shape=bev_shape,
    point_cloud_range=sensor_range,
    roi_xy=flashocc_head["roi_xy"],
    output_resolution=flashocc_head["output_resolution"],
    num_z=flashocc_head["num_z"],
    z_range=flashocc_head["z_range"],
)
occ_evaluator = dict(type=Occ3DMetric, target=occ_target, num_classes=flashocc_head["num_classes"], free_class=0)
train_pipeline = [
    dict(step, point_cloud_range=sensor_range, box_point_cloud_range=point_cloud_range)
    if str(step["type"]) == str(FilterLidarRange)
    else step
    for step in detection_transforms
] + [map_target, occ_target, pack_detection_inputs]
train_dataloader = dict(
    train_dataloader,
    batch_size=4,
    dataset=dict(
        train_dataloader["dataset"],
        dataset=dict(train_dataloader["dataset"]["dataset"], pipeline=train_pipeline),
    ),
)
test_pipeline = [
    dict(step, point_cloud_range=sensor_range) if str(step["type"]) == str(FilterLidarRange) else step
    for step in test_pipeline
]
val_dataloader = dict(val_dataloader, dataset=dict(val_dataloader["dataset"], pipeline=test_pipeline))
test_dataloader = val_dataloader
val_evaluator = [bbox_evaluator, map_evaluator, occ_evaluator]
test_evaluator = val_evaluator

default_hooks = dict(
    default_hooks,
    trackio=dict(default_hooks["trackio"], project="panobench-nuscenes-02m"),
)
optim_wrapper = dict(optim_wrapper, accumulative_counts=5)
work_dir = "./work_dirs/bevformerv2_pillars_r50_panobench_nuscenes_02m_driving"

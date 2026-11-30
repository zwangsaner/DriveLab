# Copyright (c) OpenMMLab. All rights reserved.
from os import getenv

from mmengine.config import read_base
from projects.bevformer_pillars.datasets.occ_data import LoadPanoBenchNuScenes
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
        enable_occ,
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
        pretrained,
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

flashocc_head = dict(
    flashocc_head,
    output_resolution=0.2,
    num_z=32,
    z_range=(-2.0, 4.4),
    num_classes=17,
)
model = dict(model, occ_head=flashocc_head)

occ_target = dict(
    type=LoadPanoBenchNuScenes,
    occ_root=getenv("PANOBENCH_OCC_ROOT", "data/canonical_occ/panobench_nuscenes/vs_0.2"),
    bev_grid_range=bev_grid_range,
    bev_shape=bev_shape,
    point_cloud_range=point_cloud_range,
    roi_xy=flashocc_head["roi_xy"],
    output_resolution=flashocc_head["output_resolution"],
    num_z=flashocc_head["num_z"],
    z_range=flashocc_head["z_range"],
)
occ_evaluator = dict(type=Occ3DMetric, target=occ_target, num_classes=flashocc_head["num_classes"], free_class=0)
train_pipeline = [*detection_transforms, map_target, occ_target, pack_detection_inputs]
train_dataloader = dict(
    train_dataloader,
    batch_size=4,
    dataset=dict(
        train_dataloader["dataset"],
        dataset=dict(train_dataloader["dataset"]["dataset"], pipeline=train_pipeline),
    ),
)
test_dataloader = val_dataloader
val_evaluator = [bbox_evaluator, map_evaluator, occ_evaluator]
test_evaluator = val_evaluator

optim_wrapper = dict(optim_wrapper, accumulative_counts=5)
work_dir = "./work_dirs/bevformer_pillars_r50_panobench_nuscenes_02m"

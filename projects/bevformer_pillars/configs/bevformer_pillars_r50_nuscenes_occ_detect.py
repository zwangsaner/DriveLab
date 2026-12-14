# Copyright (c) OpenMMLab. All rights reserved.
from mmengine.config import read_base

with read_base():
    from ._base_.nuscenes_data import (
        data_prefix,
        dataset,
        detection_transforms,
        map_target,
        pack_detection_inputs,
        test_dataloader,
        test_pipeline,
        to_key_ego,
        train_dataloader,
        val_dataloader,
        val_evaluator,
    )
    from ._base_.runtime import *  # noqa: F403
    from .bev_grid import *  # noqa: F403

    # Keep the detection dataloaders and metrics when inheriting the occupancy model.
    from .head_flashocc import flashocc_head, model, occ_evaluator, occ_target, pretrained_checkpoints
    from .head_transfusion import transfusion_head

model = dict(model, bbox_head=transfusion_head)

# BEVTaskRunner keeps the targets and metrics for the active heads.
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

work_dir = "./work_dirs/bevformerv2_pillars_r50_nuscenes_occ_detect"

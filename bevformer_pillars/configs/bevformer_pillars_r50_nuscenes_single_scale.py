# Copyright (c) OpenMMLab. All rights reserved.
from mmengine.config import read_base
from torch.nn import Identity

with read_base():
    from ..engine.config import (
        occ_target_from_head,
        task_heads_with_channels,
        with_cbgs_dataset,
        with_pretrained_checkpoints,
    )
    from .bevformer_pillars_r50_nuscenes import *  # noqa: F401,F403

bev_channels = model["fusion_layer"]["out_channels"]
flashocc_head = dict(flashocc_head, in_channels=bev_channels)
model = with_pretrained_checkpoints(
    model, pretrained_checkpoints["camera"]["bevformer_tiny"], pretrained_checkpoints["lidar"]
)
model = dict(
    model,
    pts_backbone=dict(
        model["pts_backbone"],
        out_channels=[bev_channels],
        layer_strides=[1],
        layer_nums=[1],  # one extra convolution after the stage's first layer
    ),
    pts_neck=dict(type=Identity),
    occ_head=flashocc_head,
)
model = dict(model, **task_heads_with_channels(model, bev_channels))

# Standalone dataset tools also use the enabled occupancy target.
occ_target = occ_target_from_head(occ_target, model["occ_head"], model["view_transform"])
occ_evaluator = dict(occ_evaluator, target=occ_target)
train_pipeline = [*train_pipeline[:-1], occ_target, train_pipeline[-1]]
train_dataloader = with_cbgs_dataset(train_dataloader, pipeline=train_pipeline)
val_evaluator = [*val_evaluator, occ_evaluator]
test_evaluator = val_evaluator

work_dir = "./work_dirs/bevformer_pillars_r50_nuscenes_single_scale"
del occ_target_from_head, task_heads_with_channels, with_cbgs_dataset, with_pretrained_checkpoints

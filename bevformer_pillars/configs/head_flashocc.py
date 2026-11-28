# Copyright (c) OpenMMLab. All rights reserved.
from mmengine.config import read_base
from projects.bevformer_pillars.models.heads.occ_head import FlashOCCHead2D

with read_base():
    from ._base_.bevformer_pillars import *  # noqa: F401,F403

flashocc_head = dict(
    type=FlashOCCHead2D,
    in_channels=512,
    hidden_channels=256,
    num_z=16,
    num_classes=18,
    loss_weight=1.0,
    bev_grid_range=bev_grid_range,
    bev_shape=bev_shape,
    output_resolution=0.1,  # metres per output cell along X and Y
    # Key ego +x is forward and +y is left.
    roi_xy=(-10.0, -10.0, 30.0, 10.0),
)

model = dict(model, occ_head=flashocc_head)  # noqa: F405
work_dir = "./work_dirs/bevformer_pillars_r50_nuscenes_occupancy"

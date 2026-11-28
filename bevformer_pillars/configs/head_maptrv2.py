# Copyright (c) OpenMMLab. All rights reserved.
from mmengine.config import read_base
from projects.bevformer_pillars.models.heads.map_head import MapTRv2Head

with read_base():
    from ._base_.bevformer_pillars import *  # noqa: F401,F403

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

model = dict(model, map_head=maptr_head)  # noqa: F405
work_dir = "./work_dirs/bevformer_pillars_r50_nuscenes_map"

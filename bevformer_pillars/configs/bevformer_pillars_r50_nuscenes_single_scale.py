# Copyright (c) OpenMMLab. All rights reserved.
from copy import deepcopy

from torch.nn import Identity

from mmengine.config import read_base

with read_base():
    from .bevformer_pillars_r50_nuscenes_flashocc import *  # noqa: F401,F403

model = deepcopy(model)  # noqa: F405
bev_channels = model["fusion_layer"]["out_channels"]
# SECOND starts each stage with a 3x3 convolution. One extra layer gives two.
model["pts_backbone"].update(
    out_channels=[bev_channels], layer_strides=[1], layer_nums=[1]
)
model["pts_neck"] = dict(type=Identity)
for head_name in ("bbox_head", "map_head", "occ_head"):
    if model.get(head_name) is not None:
        model[head_name]["in_channels"] = bev_channels
del head_name

work_dir = "./work_dirs/bevformer_pillars_r50_nuscenes_single_scale"

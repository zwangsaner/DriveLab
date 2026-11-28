# Copyright (c) OpenMMLab. All rights reserved.
from copy import deepcopy

from mmengine.config import read_base

with read_base():
    from .bevformer_pillars_r50_nuscenes_pretrained import *  # noqa: F401,F403

# Keep the inherited nuScenes CenterPoint-Pillar checkpoint for the LiDAR PFN.
model = deepcopy(model)  # noqa: F405
model["camera_pretrained"]["checkpoint"] = (
    "https://github.com/zhiqi-li/storage/releases/download/v1.0/"
    "bevformer_tiny_epoch_24.pth"
)

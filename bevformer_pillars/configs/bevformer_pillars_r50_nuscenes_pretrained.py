# Copyright (c) OpenMMLab. All rights reserved.
from copy import deepcopy

from mmengine.config import read_base

with read_base():
    from .bevformer_pillars_r50_nuscenes import *  # noqa: F401,F403

model = deepcopy(model)  # noqa: F405
model["img_backbone"]["init_cfg"] = None
model["camera_pretrained"]["checkpoint"] = "torchvision://resnet50"
# Official nuScenes CenterPoint-Pillar (0.2 m, Circle NMS).
model["lidar_pretrained"]["checkpoint"] = (
    "https://download.openmmlab.com/mmdetection3d/v1.0.0_models/"
    "centerpoint/centerpoint_02pillar_second_secfpn_circlenms_4x8_"
    "cyclic_20e_nus/centerpoint_02pillar_second_secfpn_circlenms_"
    "4x8_cyclic_20e_nus_20220811_031844-191a3822.pth"
)

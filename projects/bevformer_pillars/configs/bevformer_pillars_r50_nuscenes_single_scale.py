# Copyright (c) OpenMMLab. All rights reserved.
from mmengine.config import read_base

with read_base():
    from .bevformer_pillars_r50_nuscenes_occ_detect import *  # noqa: F403
    from .head_maptrv2 import maptr_head

model = dict(model, map_head=maptr_head)

work_dir = "./work_dirs/bevformerv2_pillars_r50_nuscenes_single_scale"

# Copyright (c) OpenMMLab. All rights reserved.
from mmengine.config import read_base

with read_base():
    from ._base_.bevformer_pillars import *  # noqa: F401,F403
    from .head_flashocc import flashocc_head
    from .head_maptrv2 import maptr_head
    from .head_transfusion import transfusion_head

model = dict(model, bbox_head=transfusion_head, map_head=maptr_head)  # noqa: F405
enable_occ = None
work_dir = "./work_dirs/bevformer_pillars_r50_nuscenes"

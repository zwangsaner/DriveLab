# Copyright (c) OpenMMLab. All rights reserved.
from copy import deepcopy

from mmengine.config import read_base

with read_base():
    from .bevformer_pillars_r50_nuscenes_bevformer_tiny import *
    from .head_flashocc import flashocc_head

model = dict(model, occ_head=flashocc_head)
# Also expose the full three-task dataset to standalone dataset tools.
occ_target = dict(
    occ_target,
    num_z=flashocc_head["num_z"],
    roi_xy=flashocc_head["roi_xy"],
    output_resolution=flashocc_head["output_resolution"],
)
occ_evaluator = dict(occ_evaluator, target=occ_target)
train_pipeline = [
    *train_pipeline[:-1],
    occ_target,
    train_pipeline[-1],
]
train_dataloader = deepcopy(train_dataloader)
train_dataloader["dataset"]["dataset"]["pipeline"] = train_pipeline
val_evaluator = [*val_evaluator, occ_evaluator]
test_evaluator = val_evaluator
work_dir = "./work_dirs/bevformer_pillars_r50_nuscenes_flashocc"

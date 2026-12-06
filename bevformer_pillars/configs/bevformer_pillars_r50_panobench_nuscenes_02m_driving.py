# Copyright (c) OpenMMLab. All rights reserved.
from mmengine.config import read_base

with read_base():
    from .bevformer_pillars_r50_panobench_nuscenes_02m import *  # noqa: F403


# Each tuple lists original PanoBench-nuScenes semantic IDs for one output class.
occ_class_groups = (
    ("free", (0,)),
    ("motor_vehicle", (4, 3, 5, 9, 10)),
    ("pedestrian", (7,)),
    ("two_wheeler", (2, 6)),
    ("traffic_obstacle", (1, 8)),
    ("drivable_surface", (11,)),
    ("sidewalk", (13,)),
    ("other_ground", (12, 14)),
    ("static_obstacle", (15, 16)),
)

flashocc_head = dict(flashocc_head, num_classes=len(occ_class_groups))
model = dict(model, occ_head=flashocc_head)
occ_target = dict(occ_target, class_groups=occ_class_groups)
occ_evaluator = dict(occ_evaluator, target=occ_target, num_classes=len(occ_class_groups))
train_pipeline = [
    occ_target if str(step["type"]) == "LoadPanoBenchNuScenes" else step
    for step in train_pipeline
]
train_dataloader = dict(
    train_dataloader,
    dataset=dict(
        train_dataloader["dataset"],
        dataset=dict(train_dataloader["dataset"]["dataset"], pipeline=train_pipeline),
    ),
)
val_evaluator = [bbox_evaluator, map_evaluator, occ_evaluator]
test_evaluator = val_evaluator

work_dir = "./work_dirs/bevformerv2_pillars_dla34_panobench_nuscenes_02m_driving"

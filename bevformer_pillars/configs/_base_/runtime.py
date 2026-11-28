# Copyright (c) OpenMMLab. All rights reserved.
from torch.optim import AdamW

from mmdet3d.visualization import Det3DLocalVisualizer
from mmengine.hooks import (
    CheckpointHook,
    DistSamplerSeedHook,
    IterTimerHook,
    LoggerHook,
    ParamSchedulerHook,
)
from mmengine.optim import CosineAnnealingLR, LinearLR, OptimWrapper
from mmengine.runner import EpochBasedTrainLoop, LogProcessor, TestLoop, ValLoop
from mmengine.visualization import LocalVisBackend
from projects.bevformer_pillars.engine.task_runner import BEVTaskRunner


def _registry_name(cls):
    # A dumped config also needs the short name. MMEngine's lazy import
    # objects stringify to the imported symbol while parsing the source file.
    return cls.__name__ if isinstance(cls, type) else str(cls)


# The upstream head also builds registry components internally in this scope.
default_scope = "mmdet3d"
runner_type = BEVTaskRunner

train_cfg = dict(type=EpochBasedTrainLoop, max_epochs=20, val_interval=1)
val_cfg = dict(type=ValLoop)
test_cfg = dict(type=TestLoop)
optim_wrapper = dict(
    # MMDetection3D's train.py checks this name when handling --amp.
    type=_registry_name(OptimWrapper),
    optimizer=dict(type=AdamW, lr=1e-4, weight_decay=0.01),
    clip_grad=dict(max_norm=35, norm_type=2),
)
param_scheduler = [
    dict(
        type=LinearLR,
        start_factor=0.1,
        begin=0,
        end=1,
        by_epoch=True,
        convert_to_iter_based=True,
    ),
    dict(
        type=CosineAnnealingLR,
        T_max=19,
        eta_min=1e-6,
        begin=1,
        end=20,
        by_epoch=True,
        convert_to_iter_based=True,
    ),
]
default_hooks = dict(
    timer=dict(type=IterTimerHook),
    logger=dict(type=LoggerHook, interval=50),
    param_scheduler=dict(type=ParamSchedulerHook),
    checkpoint=dict(type=CheckpointHook, interval=1),
    sampler_seed=dict(type=DistSamplerSeedHook),
)
visualizer = dict(
    type=Det3DLocalVisualizer,
    name="visualizer",
    vis_backends=[dict(type=LocalVisBackend)],
)
env_cfg = dict(
    cudnn_benchmark=False,
    dist_cfg=dict(backend="nccl"),
    mp_cfg=dict(mp_start_method="fork", opencv_num_threads=0),
)
log_processor = dict(type=LogProcessor, window_size=50, by_epoch=True)
log_level = "INFO"
load_from = None
resume = False
del _registry_name

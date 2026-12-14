# Copyright (c) OpenMMLab. All rights reserved.
from mmengine.config import read_base

from projects.bevformer_pillars.engine.task_runner import BEVTaskRunner
from projects.bevformer_pillars.engine.trackio_hook import TrackioHook

with read_base():
    from drivelab.configs.runtime import *  # noqa: F403

runner_type = BEVTaskRunner
default_hooks = dict(default_hooks, trackio=dict(type=TrackioHook))

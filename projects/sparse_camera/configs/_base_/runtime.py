# Copyright (c) OpenMMLab. All rights reserved.
from mmengine.config import read_base

from projects.sparse_camera.engine.task_runner import SparseTaskRunner
from projects.sparse_camera.engine.trackio_hook import TrackioHook

with read_base():
    from drivelab.configs.runtime import *  # noqa: F403

runner_type = SparseTaskRunner
default_hooks = dict(default_hooks, trackio=dict(type=TrackioHook))

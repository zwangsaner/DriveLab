# Copyright (c) OpenMMLab. All rights reserved.
import pytest
from mmengine.config import Config
from mmengine.registry import DefaultScope

from projects.bevformer_pillars.engine.task_runner import configure_task_data
from projects.bevformer_pillars.tests.helpers import SINGLE_SCALE_CONFIG


@pytest.fixture(autouse=True)
def mmengine_scope():
    with DefaultScope.overwrite_default_scope("mmengine"):
        yield


@pytest.fixture(scope="module")
def cfg():
    return Config.fromfile(SINGLE_SCALE_CONFIG)


@pytest.fixture
def occ_cfg(cfg):
    return configure_task_data(cfg)

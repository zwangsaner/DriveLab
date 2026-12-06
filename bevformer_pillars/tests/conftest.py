# Copyright (c) OpenMMLab. All rights reserved.
import pytest
from mmengine.config import Config
from mmengine.registry import DefaultScope
from bevformer_pillars.engine.task_runner import configure_task_data
from bevformer_pillars.tests.helpers import BASE_CONFIG


@pytest.fixture(autouse=True)
def mmengine_scope():
    with DefaultScope.overwrite_default_scope("mmengine"):
        yield


@pytest.fixture(scope="module")
def cfg():
    return Config.fromfile(BASE_CONFIG)


@pytest.fixture
def occ_cfg():
    cfg = Config.fromfile(BASE_CONFIG)
    cfg.merge_from_dict(dict(pretrained="bevformer_tiny", enable_occ=True))
    return configure_task_data(cfg)

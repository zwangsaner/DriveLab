# Copyright (c) OpenMMLab. All rights reserved.
import pytest
from mmengine.config import Config
from projects.bevformer_pillars.engine.task_runner import configure_task_data
from projects.bevformer_pillars.tests.helpers import BASE_CONFIG

from mmdet3d.utils import register_all_modules


@pytest.fixture(scope="session", autouse=True)
def register_mmdet3d():
    register_all_modules()


@pytest.fixture(scope="module")
def cfg():
    return Config.fromfile(BASE_CONFIG)


@pytest.fixture
def occ_cfg():
    cfg = Config.fromfile(BASE_CONFIG)
    cfg.merge_from_dict(dict(pretrained="bevformer_tiny", enable_occ=True))
    return configure_task_data(cfg)

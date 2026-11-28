# Copyright (c) OpenMMLab. All rights reserved.
import pytest

from mmdet3d.utils import register_all_modules
from mmengine.config import Config
from projects.bevformer_pillars.tests.helpers import BASE_CONFIG


@pytest.fixture(scope="session", autouse=True)
def register_mmdet3d():
    register_all_modules()


@pytest.fixture(scope="module")
def cfg():
    return Config.fromfile(BASE_CONFIG)

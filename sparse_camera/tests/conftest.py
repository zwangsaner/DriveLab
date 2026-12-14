import pytest
from mmengine.registry import DefaultScope


@pytest.fixture(autouse=True)
def mmengine_scope():
    with DefaultScope.overwrite_default_scope("mmengine"):
        yield

"""Import compatibility for config snapshots and checkpoint class paths."""

from importlib import import_module
from pathlib import Path

import pytest
from mmengine.config import Config

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "name, config, components",
    [
        (
            "bevformer_pillars",
            "bevformer_pillars_r50_nuscenes_single_scale.py",
            ("models.detector.BEVFormerPillarFusion", "engine.task_runner.BEVTaskRunner"),
        ),
        (
            "sparse_camera",
            "sparse_camera_r50_mdc610.py",
            ("models.sparse_camera.SparseCameraDetector", "engine.task_runner.SparseTaskRunner"),
        ),
    ],
)
def test_snapshot_paths_and_legacy_configs(name, config, components):
    for component in (*components, "datasets.nuscenes.TemporalNuScenesDataset", "engine.trackio_hook.TrackioHook"):
        module, attribute = component.rsplit(".", 1)
        old = import_module(f"{name}.{module}")
        canonical = import_module(f"projects.{name}.{module}")
        assert getattr(old, attribute) is getattr(canonical, attribute)
    relative = Path(name, "configs", config)
    old = Config.fromfile(ROOT / relative)
    new = Config.fromfile(ROOT / "projects" / relative)
    assert old.model.type is new.model.type
    assert old.work_dir == new.work_dir

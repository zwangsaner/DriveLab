"""Cross-project contracts for shared geometry, evaluation and telemetry."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from drivelab.engine.tracking import select_trackio_metrics
from drivelab.engine.trackio_hook import TrackioHook
from drivelab.evaluation.detection_metric import EgoNuScenesMetric
from drivelab.geometry.projection import augmented_camera_projection
from projects.bevformer_pillars import TrackioHook as FusionHook
from projects.bevformer_pillars.evaluation.detection_metric import EgoNuScenesMetric as FusionMetric
from projects.bevformer_pillars.models.encoders import view_transform
from projects.sparse_camera.engine.trackio_hook import TrackioHook as CameraHook
from projects.sparse_camera.evaluation.detection_metric import EgoNuScenesMetric as CameraMetric
from projects.sparse_camera.geometry import projection


def test_shared_components_retain_project_defaults():
    assert projection.augmented_camera_projection is augmented_camera_projection
    assert view_transform.augmented_camera_projection is augmented_camera_projection
    assert issubclass(FusionMetric, EgoNuScenesMetric) and issubclass(CameraMetric, EgoNuScenesMetric)
    fusion, camera = FusionHook(), CameraHook()
    assert isinstance(fusion, TrackioHook) and isinstance(camera, TrackioHook)
    assert fusion.project == "bevformer-pillars" and fusion.show_lidar
    assert camera.project == "sparse-camera" and not camera.show_lidar
    runner = SimpleNamespace(cfg={})
    assert len(fusion._occ_class_names(runner, None)) == 18
    assert len(camera._occ_class_names(runner, None)) == 9
    sample = SimpleNamespace(pred_occ_blocks=SimpleNamespace(indices=[1, 2]))
    model = SimpleNamespace(occ_head=SimpleNamespace(query=range(10)))
    assert camera.occupancy_caption(model, sample) == "2/10 active blocks"
    assert fusion.occupancy_caption(model, sample) == ""


@pytest.mark.parametrize("hook,key", [(CameraHook, "_previous"), (FusionHook, "_prev_frames")])
def test_missing_preview_does_not_rerun_or_change_stream_state(hook, key, tmp_path):
    model = torch.nn.Module().eval()
    model.test_step = Mock()
    model.occ_head = object()
    previous = object()
    setattr(model, key, previous)
    runner = SimpleNamespace(
        model=model,
        val_dataloader=SimpleNamespace(dataset=[{"inputs": {}}]),
        cfg={},
        logger=Mock(),
        work_dir=tmp_path,
        _train_loop=None,
    )
    tracker = hook(strict=True)
    tracker._run = Mock()
    tracker.before_val_epoch(runner)
    tracker.after_val_epoch(runner)
    model.test_step.assert_not_called()
    tracker._run.log.assert_not_called()
    runner.logger.warning.assert_called_once()
    assert getattr(model, key) is previous and not model.training


def test_timing_only_training_row_does_not_become_validation():
    metrics, validation = select_trackio_metrics({"time": 0.5}, 4)
    assert not validation
    assert metrics["perf/samples_per_s"] == 8
    metrics, validation = select_trackio_metrics({"val/occ/IoU/0": 0.75}, 1, detailed=True)
    assert validation and metrics["val_occ/class_0_IoU"] == 0.75

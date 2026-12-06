from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from bevformer_pillars.tools import track_training
from bevformer_pillars.tools.panobench_scene import voxel_faces
from bevformer_pillars.tools.render_panobench import top_occupancy
from bevformer_pillars.tools.track_training import select_metrics


def test_training_metrics_group_weighted_task_losses():
    row = {
        "loss": 24.5, "loss_heatmap": 6.0, "layer_-1_loss_bbox": 4.0,
        "map.d0.one2many.loss_pts": 4.0, "map.loss_pts": 3.0, "occ.loss_ce": 5.0,
        "loss_lidar_depth": 1.5, "occ.loss_coarse_geometry": 1.0,
        "matched_ious": 0.25, "time": 0.5, "data_time": 0.1, "memory": 12288,
        "lr": 1e-4, "grad_norm": float("inf"), "step": 50,
    }
    assert select_metrics(row, batch_size=4) == ({
        "train/det_loss": 10.0, "train/map_loss": 7.0, "train/occ_loss": 6.0,
        "aux/lidar_depth_loss": 1.5, "aux/occ_coarse_geometry_loss": 1.0,
        "perf/samples_per_s": 8.0, "perf/gpu_peak_gib": 12.0, "optim/lr": 1e-4,
    }, False)


def test_validation_keeps_one_metric_per_task():
    row = {
        "val/NuScenes metric/pred_instances_3d_NuScenes/NDS": 0.4,
        "val/NuScenes metric/pred_instances_3d_NuScenes/mAP": 0.3,
        "val/map/mAP": 0.2, "val/map/divider/AP": 0.45,
        "val/occ/mIoU": 0.1, "val/occ/IoU/0": 0.9, "time": 1.0, "step": 1,
    }
    assert select_metrics(row, batch_size=4) == ({
        "val/det_NDS": 0.4, "val/map_mAP": 0.2, "val/occ_mIoU": 0.1,
    }, True)


def test_preview_starts_source_module_with_paths_from_callers_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = Path("run/config.py")
    config.parent.mkdir()
    checkpoint = config.with_name("iter_5.pth")
    checkpoint.touch()
    launcher = Mock()
    monkeypatch.setattr(track_training.subprocess, "run", launcher)
    args = SimpleNamespace(
        preview_config=config, preview_unit="iter", preview_index=2, model_python=Path(".venv/bin/python"),
    )

    output = track_training._preview(args, 5)

    launcher.assert_called_once_with(
        [tmp_path / args.model_python, "-m", "bevformer_pillars.tools.render_panobench",
         tmp_path / config, tmp_path / checkpoint, tmp_path / output, "--object3d", "--index", "2"],
        cwd=Path(track_training.__file__).resolve().parents[2], check=True,
    )


def test_occ_preview_respects_height_and_validity():
    labels = np.array([[[4, 0, 16]], [[10, 0, 7]], [[0, 11, 15]], [[1, 2, 3]]])
    valid = np.array([[[True, True, True]], [[True, True, False]],
                      [[True, False, False]], [[False, False, False]]])
    np.testing.assert_array_equal(top_occupancy(labels, valid), [[16], [10], [0], [17]])


def test_3d_voxel_surface_uses_native_metric_height():
    labels = np.array([[[4, 4, 16]]])
    valid = np.array([[[True, True, False]]])
    quads, classes = map(np.concatenate, zip(*voxel_faces(labels, valid, (0, 0, -2, 0.2, 0.2, -1.4))))
    assert quads.shape == (10, 4, 3)  # Two adjacent cubes share one internal face.
    np.testing.assert_array_equal(classes, 4)
    np.testing.assert_allclose(np.unique(quads[..., 2]), [-2, -1.8, -1.6])
    assert not np.any(np.all(np.isclose(quads[..., 2], -1.8), axis=1))

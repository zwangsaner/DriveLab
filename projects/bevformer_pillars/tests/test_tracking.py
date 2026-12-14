from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch
from mmengine.config import Config
from mmengine.logging import MessageHub
from mmengine.runner import LogProcessor
from mmengine.structures import InstanceData
from trackio.sqlite_storage import SQLiteStorage

from mmdet3d.structures import Det3DDataSample, LiDARInstance3DBoxes
from projects.bevformer_pillars import TrackioHook
from projects.bevformer_pillars.engine.bev_vis import (
    corridor_profile_xz,
    occupancy_error_surface,
    render_occupancy_bev,
)
from projects.bevformer_pillars.engine.task_runner import configure_task_data
from projects.bevformer_pillars.tests.helpers import SINGLE_SCALE_CONFIG
from projects.bevformer_pillars.tools import track_training
from projects.bevformer_pillars.tools.panobench_scene import voxel_faces, write_scene
from projects.bevformer_pillars.tools.render_panobench import (
    BOX_COLOR,
    MAP_COLORS,
    OCC_COLORS,
    OCC_NAMES,
    POINT_COLOR,
    top_occupancy,
)
from projects.bevformer_pillars.tools.track_training import select_metrics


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
        [tmp_path / args.model_python, "-m", "projects.bevformer_pillars.tools.render_panobench",
         tmp_path / config, tmp_path / checkpoint, tmp_path / output, "--object3d", "--index", "2"],
        cwd=Path(track_training.__file__).resolve().parents[3], check=True,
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


def test_occ3d_18_class_top_and_corridor_respect_free_class_17(tmp_path):
    # Class 0 in Occ3D is 'others' (foreground), class 17 is 'free', 18 is unobserved.
    gt = np.full((12, 10, 4), 17, dtype=np.uint8)
    gt[0, :, :] = 255  # unobserved
    gt[4:8, 4:6, 1] = 0  # Occ3D class 0 ('others') must be treated as occupied, not free!
    gt[5:7, 4:6, 2] = 4  # 'car' above 'others'
    pred = gt.copy()
    pred[pred == 255] = 17
    pred[9, 5, 1] = 7  # false positive pedestrian

    valid = gt != 255
    top_gt = top_occupancy(gt, valid, num_classes=18, free_class=17)
    top_pr = top_occupancy(pred, valid, num_classes=18, free_class=17)
    assert top_gt[0, 5] == 18  # unobserved
    assert top_gt[4, 5] == 0  # 'others' preserved
    assert top_gt[5, 5] == 4  # higher 'car' wins
    assert top_gt[2, 2] == 17  # free

    err = occupancy_error_surface(top_gt, top_pr, unobserved_id=18, free_class=17)
    assert err[0, 5] == 6  # unobserved
    assert err[5, 5] == 2  # object match
    assert err[9, 5] == 4  # FP
    assert err[2, 2] == 0  # True free

    prof = corridor_profile_xz(gt, valid, (-10.0, 10.0), num_classes=18, free_class=17)
    assert prof.shape == (12, 4)
    assert prof[5, 2] == 4 and prof[4, 1] == 0

    out = render_occupancy_bev(
        occ_gt=gt,
        occ_pred=pred,
        grid_range=(-10.0, -10.0, -1.0, 30.0, 10.0, 5.4),
        num_classes=18,
        free_class=17,
        output_path=tmp_path / "occ3d_bev.png",
    )
    assert out.is_file() and out.stat().st_size > 10_000


def test_write_scene_handles_all_free_early_predictions_and_missing_lidar(tmp_path):
    labels = np.zeros((4, 4, 2), dtype=np.uint8)
    valid = np.ones_like(labels, dtype=bool)
    out = tmp_path / "empty_occ.glb"
    write_scene(
        out,
        points=None,
        boxes=None,
        vectors=None,
        labels=labels,
        valid=valid,
        bounds=(-10.0, -10.0, -2.0, 30.0, 10.0, 4.4),
        palette=(BOX_COLOR, POINT_COLOR, MAP_COLORS, OCC_COLORS, OCC_NAMES),
        sample="tok001",
    )
    assert out.is_file() and out.stat().st_size > 100


def test_bevformer_trackio_hook_logs_detailed_metrics_and_partial_or_full_heads(tmp_path):
    cfg = Config.fromfile(SINGLE_SCALE_CONFIG)
    assert cfg.default_hooks.trackio.type is TrackioHook
    cfg.default_hooks.trackio = None
    assert "trackio" not in configure_task_data(cfg).default_hooks

    work_dir = tmp_path / "bev_run"
    store_dir = tmp_path / "trackio"
    work_dir.mkdir()
    hook = TrackioHook(
        project="bevformer-pillars-test",
        run_name="bev-unit",
        store_dir=store_dir,
        preview_indices=0,
        interval=1,
        strict=True,
    )

    hub = MessageHub.get_instance(f"bev-trackio-{tmp_path.name}")
    hub.update_scalar("train/loss", 19.0)
    hub.update_scalar("train/loss_heatmap", 4.0)
    hub.update_scalar("train/layer_-1_loss_bbox", 5.0)
    hub.update_scalar("train/map.loss_pts", 4.0)
    hub.update_scalar("train/occ.loss_ce", 5.0)
    hub.update_scalar("train/occ.loss_coarse_geometry", 1.0)
    hub.update_scalar("train/lr", 2e-4)
    hub.update_scalar("train/time", 0.5)

    sample = Det3DDataSample()
    sample.set_metainfo(dict(sample_idx=0, token="bevframe01", occ_grid_range=(-10.0, -10.0, -1.0, 30.0, 10.0, 5.4)))
    boxes = LiDARInstance3DBoxes(torch.tensor([[55.0, 12.0, 0.0, 4.6, 1.9, 1.6, 0.4, 1.2, 0.0]]), box_dim=9)
    sample.gt_instances_3d = InstanceData(bboxes_3d=boxes, labels_3d=torch.tensor([0]))
    sample.pred_instances_3d = InstanceData(
        bboxes_3d=boxes, labels_3d=torch.tensor([0]), scores_3d=torch.tensor([0.92])
    )
    xs = torch.linspace(-20.0, 75.0, 20)
    pts = torch.stack((xs, torch.full_like(xs, -15.0)), dim=-1).unsqueeze(0)
    sample.gt_map_vectors = InstanceData(points=pts, labels=torch.tensor([1]))
    sample.pred_map_vectors = InstanceData(points=pts, labels=torch.tensor([1]), scores=torch.tensor([0.81]))
    occ = torch.full((40, 20, 4), 17, dtype=torch.uint8)
    occ[10:20, 8:12, 1:3] = 4
    sample.gt_occ_semantics = occ
    sample.pred_occ_semantics = occ.clone()

    occ_metric = SimpleNamespace(
        loader=SimpleNamespace(class_groups=None, output_grid_range=(-10.0, -10.0, -1.0, 30.0, 10.0, 5.4)),
        num_classes=18,
        free_class=17,
    )
    map_metric = SimpleNamespace(targets=SimpleNamespace(patch=SimpleNamespace(bounds=(-30.0, -30.0, 80.0, 30.0))))
    model = SimpleNamespace(
        bbox_head=SimpleNamespace(bbox_coder=SimpleNamespace(post_center_range=[-30.0, -30.0, -1.0, 80.0, 30.0, 5.4])),
        map_head=SimpleNamespace(point_cloud_range=[-30.0, -30.0, -1.0, 80.0, 30.0, 5.4]),
        occ_head=SimpleNamespace(num_classes=18, free_class=17),
    )
    runner = SimpleNamespace(
        work_dir=str(work_dir),
        timestamp="20261214_213500",
        cfg=Config(dict(point_cloud_range=[-30.0, -30.0, -1.0, 80.0, 30.0, 5.4])),
        model=model,
        hooks=[],
        logger=SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None),
        message_hub=hub,
        log_processor=LogProcessor(window_size=1),
        _train_dataloader=SimpleNamespace(batch_size=4),
        train_dataloader=[0],
        train_loop=SimpleNamespace(dataloader=[0], max_epochs=20, max_iters=20),
        max_epochs=20,
        max_iters=20,
        val_dataloader=SimpleNamespace(dataset=SimpleNamespace(metainfo=dict())),
        val_evaluator=SimpleNamespace(metrics=[map_metric, occ_metric]),
        optim_wrapper=SimpleNamespace(accumulative_counts=5),
        _train_loop=SimpleNamespace(),
        iter=49,
        epoch=1,
    )

    lidar_points = [torch.randn((300, 5)) * 15.0]
    camera = np.array([[64.0, -60, 0, 0], [32.0, 0, -60, 90], [1.0, 0, 0, 0]])
    sample.set_metainfo(dict(ego2img=np.tile(camera, (6, 1, 1)), bev_frame="ego"))
    images = [torch.zeros((6, 3, 64, 128), dtype=torch.uint8)]
    hook.before_train(runner)
    hook.after_train_iter(runner, batch_idx=0)
    runner.iter = 50
    hook.before_val_epoch(runner)
    hook.after_val_iter(
        runner, batch_idx=0, data_batch={"inputs": {"points": lidar_points, "img": images}}, outputs=[sample]
    )
    hook.after_val_epoch(
        runner,
        metrics={
            "NuScenes metric/pred_instances_3d_NuScenes/NDS": 0.52,
            "NuScenes metric/pred_instances_3d_NuScenes/mAP": 0.41,
            "map/mAP": 0.46,
            "occ/mIoU": 0.39,
            "occ/IoU/4": 0.55,
        },
    )
    hook.after_train(runner)

    logs = SQLiteStorage.get_logs("bevformer-pillars-test", run="bev-unit")
    logged_keys = {k for row in logs for k in row}
    assert {
        "train/total_loss",
        "train/det_loss",
        "train/map_loss",
        "train/occ_loss",
        "aux/occ_coarse_geometry_loss",
        "val/det_NDS",
        "val/det_mAP",
        "val/map_mAP",
        "val/occ_mIoU",
        "val_occ/car_IoU",
        "visuals/detection_bev",
        "visuals/vector_map_bev",
        "visuals/occupancy_bev",
        "visuals/occupancy_voxels",
        "visuals/multitask_bev",
        "visuals/camera_projection",
        "visuals/ground_truth_3d",
        "visuals/prediction_3d",
        "visuals/det_map_ground_truth_3d",
        "visuals/det_map_prediction_3d",
        "visuals/occupancy_ground_truth_3d",
        "visuals/occupancy_prediction_3d",
    }.issubset(logged_keys)

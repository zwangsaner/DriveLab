"""Tests for Sparse Camera's native TrackioHook and per-task BEV visualizations."""

from types import SimpleNamespace

import numpy as np
import torch
from mmengine.config import Config
from mmengine.logging import MessageHub
from mmengine.runner import LogProcessor
from mmengine.structures import InstanceData
from trackio.sqlite_storage import SQLiteStorage

from mmdet3d.structures import Det3DDataSample, LiDARInstance3DBoxes

from projects.sparse_camera.engine.task_runner import configure_task_data
from projects.sparse_camera.engine.trackio_hook import TrackioHook, select_trackio_metrics
from projects.sparse_camera.tools.export_sparse_camera import CONFIG


def _sample_prediction(sample_idx=0, token="sample001"):
    sample = Det3DDataSample()
    sample.set_metainfo(
        dict(
            sample_idx=sample_idx,
            token=token,
            occ_grid_range=(-10.2, -10.2, -2.0, 30.0, 10.2, 4.4),
        )
    )
    gt_boxes = LiDARInstance3DBoxes(
        torch.tensor(
            [
                [12.0, 2.0, -0.5, 4.5, 1.9, 1.6, 0.1, 3.0, 0.2],
                [64.0, -18.0, -0.4, 4.4, 1.8, 1.5, -0.3, 0.0, 0.0],
            ]
        ),
        box_dim=9,
    )
    sample.gt_instances_3d = InstanceData(bboxes_3d=gt_boxes, labels_3d=torch.tensor([0, 8]))
    pred_boxes = LiDARInstance3DBoxes(
        torch.tensor(
            [
                [12.2, 1.9, -0.5, 4.4, 1.9, 1.6, 0.12, 2.8, 0.1],
                [63.5, -17.8, -0.4, 4.3, 1.8, 1.5, -0.25, 0.0, 0.0],
            ]
        ),
        box_dim=9,
    )
    sample.pred_instances_3d = InstanceData(
        bboxes_3d=pred_boxes,
        labels_3d=torch.tensor([0, 8]),
        scores_3d=torch.tensor([0.86, 0.61]),
    )
    line_x = torch.linspace(-25.0, 72.0, 20)
    gt_pts = torch.stack(
        [
            torch.stack((line_x, torch.full_like(line_x, 3.5)), dim=-1),
            torch.stack((line_x, torch.full_like(line_x, -21.0)), dim=-1),
        ]
    )
    sample.gt_map_vectors = InstanceData(points=gt_pts, labels=torch.tensor([0, 2]))
    sample.pred_map_vectors = InstanceData(
        points=gt_pts + 0.15,
        labels=torch.tensor([0, 2]),
        scores=torch.tensor([0.88, 0.72]),
    )

    occ_gt = torch.zeros((201, 102, 32), dtype=torch.uint8)
    occ_gt[0:10, :, :] = 255  # unobserved strip
    occ_gt[20:180, 30:72, 9:11] = 5  # drivable surface
    occ_gt[75:95, 46:56, 11:18] = 1  # motor vehicle
    occ_pred = occ_gt.clone()
    occ_pred[occ_pred == 255] = 0
    occ_pred[95:100, 48:54, 11:16] = 1  # small FP
    sample.gt_occ_semantics = occ_gt
    sample.pred_occ_semantics = occ_pred
    sample.pred_occ_blocks = InstanceData(indices=torch.zeros((128, 3), dtype=torch.long))
    return sample


def test_sparse_camera_config_supports_disabling_trackio_hook_with_none(tmp_path):
    cfg = Config.fromfile(CONFIG)
    assert cfg.default_hooks.trackio.type is TrackioHook
    cfg.default_hooks.trackio = None
    resolved = configure_task_data(cfg)
    assert "trackio" not in resolved.default_hooks

    cfg2 = Config.fromfile(CONFIG)
    snapshot = tmp_path / "sparse_snapshot.py"
    configure_task_data(cfg2).dump(snapshot)
    reloaded = Config.fromfile(snapshot)
    assert reloaded.default_hooks.trackio.type == "projects.sparse_camera.engine.trackio_hook.TrackioHook"


def test_sparse_camera_detailed_metrics_group_sparse_losses_and_named_occ_iou():
    train_row = {
        "loss": 14.2,
        "det.d0.loss_cls": 1.5,
        "det.d2.loss_box": 2.5,
        "map.d0.loss_pts": 1.2,
        "map.d2.loss_cls": 1.8,
        "occ.d0.loss_presence": 2.0,
        "occ.loss_semantic": 3.2,
        "loss_lidar_depth": 2.0,
        "lr": 1e-4,
        "grad_norm": 8.5,
        "time": 0.25,
        "data_time": 0.04,
        "memory": 8192,
    }
    selected, is_val = select_trackio_metrics(train_row, batch_size=2, detailed=True)
    assert not is_val
    assert selected["train/total_loss"] == 14.2
    assert selected["train/det_loss"] == 4.0
    assert selected["train/map_loss"] == 3.0
    assert selected["train/occ_loss"] == 5.2
    assert selected["aux/lidar_depth_loss"] == 2.0
    assert selected["perf/samples_per_s"] == 8.0
    assert selected["perf/data_time_s"] == 0.04

    val_row = {
        "NuScenes metric/pred_instances_3d_NuScenes/NDS": 0.48,
        "NuScenes metric/pred_instances_3d_NuScenes/mAP": 0.39,
        "NuScenes metric/pred_instances_3d_NuScenes/mATE": 0.62,
        "map/mAP": 0.51,
        "map/divider/AP": 0.57,
        "occ/mIoU": 0.36,
        "occ/IoU/1": 0.44,
    }
    val_selected, is_val = select_trackio_metrics(
        val_row,
        batch_size=2,
        detailed=True,
        occ_class_names=("Free", "Motor vehicle", "Pedestrian"),
    )
    assert is_val
    assert val_selected["val/det_NDS"] == 0.48
    assert val_selected["val/det_mAP"] == 0.39
    assert val_selected["val_det/mATE"] == 0.62
    assert val_selected["val_map/divider_AP"] == 0.57
    assert val_selected["val_occ/motor_vehicle_IoU"] == 0.44


def test_sparse_camera_trackio_hook_logs_scalars_and_three_task_bev_visuals(tmp_path):
    work_dir = tmp_path / "sparse_run"
    store_dir = tmp_path / "trackio"
    work_dir.mkdir()
    hook = TrackioHook(
        project="sparse-camera-test",
        run_name="unit-run",
        store_dir=store_dir,
        interval=1,
        strict=True,
    )

    hub = MessageHub.get_instance(f"sparse-trackio-{tmp_path.name}")
    hub.update_scalar("train/loss", 9.5)
    hub.update_scalar("train/det.d2.loss_cls", 4.0)
    hub.update_scalar("train/map.d2.loss_pts", 2.5)
    hub.update_scalar("train/occ.loss_semantic", 3.0)
    hub.update_scalar("train/lr", 1e-4)
    hub.update_scalar("train/time", 0.2)

    occ_groups = (
        ("free", (0,)),
        ("motor_vehicle", (4, 3, 5, 9, 10)),
        ("pedestrian", (7,)),
        ("two_wheeler", (2, 6)),
        ("traffic_obstacle", (1, 8)),
        ("drivable_surface", (11,)),
        ("sidewalk", (13,)),
        ("other_ground", (12, 14)),
        ("static_obstacle", (15, 16)),
    )
    occ_loader = SimpleNamespace(
        class_groups=occ_groups,
        output_grid_range=(-10.2, -10.2, -2.0, 30.0, 10.2, 4.4),
    )
    occ_metric = SimpleNamespace(loader=occ_loader, num_classes=9, free_class=0)
    map_targets = SimpleNamespace(patch=SimpleNamespace(bounds=(-30.0, -30.0, 80.0, 30.0)))
    map_metric = SimpleNamespace(targets=map_targets)

    model = SimpleNamespace(
        bbox_head=SimpleNamespace(bounds=(-30.0, -30.0, -1.0, 80.0, 30.0, 5.4)),
        map_head=SimpleNamespace(point_cloud_range=(-30.0, -30.0, -1.0, 80.0, 30.0, 5.4)),
        occ_head=SimpleNamespace(
            grid_range=(-10.2, -10.2, -2.0, 30.0, 10.2, 4.4),
            num_classes=9,
            query=torch.zeros((3200, 128)),
        ),
    )
    dataset = SimpleNamespace(metainfo=dict(classes=("car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone")))
    runner = SimpleNamespace(
        work_dir=str(work_dir),
        timestamp="20261214_213000",
        cfg=Config(dict(point_cloud_range=[-30.0, -30.0, -1.0, 80.0, 30.0, 5.4])),
        model=model,
        hooks=[],
        logger=SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None),
        message_hub=hub,
        log_processor=LogProcessor(window_size=1),
        _train_dataloader=SimpleNamespace(batch_size=2, __len__=lambda self: 2),
        train_dataloader=[0, 1],
        train_loop=SimpleNamespace(dataloader=[0, 1], max_epochs=20, max_iters=40),
        max_epochs=20,
        max_iters=40,
        val_dataloader=SimpleNamespace(dataset=dataset),
        val_evaluator=SimpleNamespace(metrics=[map_metric, occ_metric]),
        optim_wrapper=SimpleNamespace(accumulative_counts=4),
        _train_loop=SimpleNamespace(),
        iter=0,
        epoch=1,
    )

    hook.before_train(runner)
    hook.after_train_iter(runner, batch_idx=0)
    runner.iter = 10
    hook.before_val_epoch(runner)
    hook.after_val_iter(runner, batch_idx=0, data_batch={"inputs": {}}, outputs=[_sample_prediction(0)])
    hook.after_val_epoch(
        runner,
        metrics={
            "NuScenes metric/pred_instances_3d_NuScenes/NDS": 0.45,
            "map/mAP": 0.38,
            "occ/mIoU": 0.31,
            "occ/IoU/1": 0.42,
        },
    )
    hook.after_train(runner)

    preview_dir = work_dir / "trackio_previews" / "epoch_1_iter_10"
    for name in ("detection_bev.png", "vector_map_bev.png", "occupancy_bev.png", "multitask_bev.png"):
        path = preview_dir / name
        assert path.is_file() and path.stat().st_size > 10_000

    logs = SQLiteStorage.get_logs("sparse-camera-test", run="unit-run")
    logged_keys = {k for row in logs for k in row}
    assert {
        "train/total_loss",
        "train/det_loss",
        "train/map_loss",
        "train/occ_loss",
        "val/det_NDS",
        "val/map_mAP",
        "val/occ_mIoU",
        "val_occ/motor_vehicle_IoU",
        "visuals/detection_bev",
        "visuals/vector_map_bev",
        "visuals/occupancy_bev",
        "visuals/multitask_bev",
    }.issubset(logged_keys)

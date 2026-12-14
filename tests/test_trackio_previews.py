"""Validation preview selection, rank ownership and media lifetime."""

from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
import trimesh
from mmengine.structures import BaseDataElement, InstanceData
from trackio.sqlite_storage import SQLiteStorage

from drivelab.engine.trackio_hook import TrackioHook
from drivelab.visualization.vis_3d_cam import render_camera_projections, write_preview_scenes
from drivelab.visualization.voxel_vis import voxel_surface


def _runner(work_dir, size):
    return SimpleNamespace(
        work_dir=work_dir,
        logger=Mock(),
        cfg={},
        model=SimpleNamespace(occ_head=SimpleNamespace()),
        val_dataloader=SimpleNamespace(dataset=range(size)),
        _train_loop=object(),
        epoch=1,
        iter=50,
    )


def _sample(idx, rank=0):
    labels = torch.full((8, 6, 4), 17, dtype=torch.uint8)
    labels[3:5, 2:4, 1:3] = 4
    return BaseDataElement(
        metainfo=dict(sample_idx=idx, token=f"rank{rank}", occ_grid_range=(-4, -3, -2, 4, 3, 2)),
        gt_occ_semantics=labels,
        pred_occ_semantics=labels.clone(),
    )


def _tracker(**options):
    tracker = TrackioHook(vis_camera_proj=False, vis_3d=False, **options)
    tracker._run = Mock()
    tracker._trackio = SimpleNamespace(Image=lambda image, caption: caption)
    return tracker


def test_uniform_samples_repeat_in_dataset_order_and_respect_interval(tmp_path):
    runner = _runner(tmp_path, 20)
    tracker = _tracker(vis_interval=2, strict=True)
    expected = [0, 2, 4, 6, 8, 10, 12, 14, 16, 19]
    with patch("drivelab.engine.trackio_hook.render_occupancy_bev") as render:
        for epoch in (1, 2, 3):
            runner.epoch = epoch
            runner.iter = 50 * epoch
            tracker.before_val_epoch(runner)
            tracker.after_val_iter(runner, 0, outputs=[_sample(i) for i in reversed(range(20))])
            assert sorted(tracker._captured_val) == (expected if epoch != 2 else [])
            tracker.after_val_epoch(runner)
            assert not tracker._captured_val
    assert render.call_count == 20
    assert tracker._run.log.call_count == 2
    for epoch, call in zip((1, 3), tracker._run.log.call_args_list, strict=True):
        assert call.kwargs["step"] == 50 * epoch
        media = call.args[0]
        assert list(media) == ["visuals/occupancy_bev", *(f"visuals/occupancy_bev_idx{i}" for i in expected[1:])]
        for idx, caption in zip(expected, media.values(), strict=True):
            assert f"Epoch {epoch} (iter {50 * epoch}) · sample #{idx} " in caption


@pytest.mark.parametrize(
    "size,options,expected",
    [
        (0, {}, ()),
        (3, {}, (0, 1, 2)),
        (10, {"preview_count": 3}, (0, 4, 9)),
        (10, {"preview_count": 0}, ()),
        (10, {"preview_count": 1, "preview_indices": [7, 2, 7]}, (7, 2)),
        (10, {"preview_indices": []}, ()),
        (10, {"enable": False}, ()),
        (10, {"vis_validation": False}, ()),
        (10, {"vis_bev": False}, ()),
    ],
)
def test_preview_selection(tmp_path, size, options, expected):
    tracker = _tracker(**options)
    tracker.before_val_epoch(_runner(tmp_path, size))
    assert tracker._val_indices == expected


@pytest.mark.parametrize("strict", [False, True])
def test_failed_sample_never_reassigns_its_key(tmp_path, strict):
    runner = _runner(tmp_path, 3)
    tracker = _tracker(preview_indices=[2, 0, 1], strict=strict)
    tracker.before_val_epoch(runner)
    tracker.after_val_iter(runner, 0, outputs=[_sample(1), _sample(2)])
    with patch("drivelab.engine.trackio_hook.render_occupancy_bev", side_effect=[ValueError("bad grid"), None]):
        if strict:
            with pytest.raises(ValueError, match="bad grid"):
                tracker.after_val_epoch(runner)
        else:
            tracker.after_val_epoch(runner)
            assert list(tracker._run.log.call_args.args[0]) == ["visuals/occupancy_bev_idx1"]
            assert runner.logger.warning.call_count == 2
    assert not tracker._captured_val and not tracker._val_indices


def test_camera_only_does_not_load_occupancy_or_emit_plain_images(tmp_path):
    runner = _runner(tmp_path, 1)
    tracker = TrackioHook(vis_bev=False, vis_3d=False, strict=True)
    tracker._run = Mock()
    tracker._trackio = SimpleNamespace(Image=lambda image, caption: caption)
    tracker.before_val_epoch(runner)
    assert not tracker._val_indices
    tracker.after_val_epoch(runner)

    runner.model.map_head = SimpleNamespace()
    sample = _sample(0)
    sample.pred_map_vectors = InstanceData(points=torch.zeros(1, 2, 2), labels=torch.tensor([0]))
    batch = {"inputs": {"img": [torch.zeros((6, 3, 64, 128), dtype=torch.uint8)]}}
    tracker.before_val_epoch(runner)
    tracker.after_val_iter(runner, 0, data_batch=batch, outputs=[sample])
    with (
        patch.object(tracker, "_resolve_occ_payload", side_effect=AssertionError),
        patch("drivelab.engine.trackio_hook.render_camera_projections") as project,
    ):
        tracker.after_val_epoch(runner)
    assert "occupancy" not in project.call_args.kwargs
    assert list(tracker._run.log.call_args.args[0]) == ["visuals/camera_projection"]


def test_surround_camera_pairs_exclude_occupancy_even_for_legacy_callers():
    images = torch.zeros(6, 3, 64, 128, dtype=torch.uint8)
    proj = torch.tensor([[64.0, -60, 0, 0], [32.0, 0, -60, 90], [1.0, 0, 0, 0]])
    meta = dict(ego2img=proj.repeat(6, 1, 1).numpy(), bev_frame="ego")
    assert render_camera_projections(images_rgb=images, metainfo=meta, occupancy={}) is None
    vectors = InstanceData(points=torch.tensor([[[10.0, 0], [15.0, 1]]]), labels=torch.tensor([0]))
    with patch("drivelab.visualization.vis_3d_cam._save_or_encode", side_effect=lambda figure, path: figure):
        figure = render_camera_projections(
            images_rgb=images,
            metainfo=meta,
            vector_map=dict(gt_vectors=vectors, pred_vectors=vectors),
            occupancy={},
        )
    assert len(figure.axes) == 12
    for gt, pred in zip(figure.axes[::2], figure.axes[1::2], strict=True):
        assert gt.get_title(loc="left") == pred.get_title(loc="left")
        assert gt.get_title(loc="right") == "Ground truth"
        assert pred.get_title(loc="right") == "Prediction"
        assert len(gt.collections) == len(pred.collections) == 1
    figure.clear()


def test_trackio_keeps_occupancy_media_without_preview_copies(tmp_path):
    runner = _runner(tmp_path, 1)
    tracker = TrackioHook(
        project="occ-only", run_name="preview", store_dir=tmp_path / "store", strict=True, save_previews=False
    )
    tracker.before_train(runner)
    try:
        tracker.before_val_epoch(runner)
        sample = _sample(0)
        # An erroneous prediction in an unobserved cell must not create a second surface.
        sample.gt_occ_semantics[0] = 255
        sample.pred_occ_semantics[0] = 7
        sample.set_metainfo(dict(ego2img=torch.eye(4).repeat(6, 1, 1).numpy(), bev_frame="ego"))
        batch = {"inputs": {"img": [torch.zeros((6, 3, 64, 128), dtype=torch.uint8)]}}
        tracker.after_val_iter(runner, 0, data_batch=batch, outputs=[sample])
        assert tracker._captured_val[0][2] is None
        tracker.after_val_epoch(runner)
    finally:
        tracker.after_train(runner)
    assert not (tmp_path / "trackio_previews").exists()
    rows = SQLiteStorage.get_logs("occ-only", run="preview")
    media = {k: v for row in rows for k, v in row.items() if k.startswith("visuals/")}
    assert set(media) == {
        "visuals/occupancy_bev",
        "visuals/occupancy_voxels",
        "visuals/occupancy_ground_truth_3d",
        "visuals/occupancy_prediction_3d",
    }
    for item in media.values():
        path = tmp_path / "store" / "media" / item["file_path"]
        assert path.read_bytes().startswith(b"glTF" if path.suffix == ".glb" else b"\x89PNG")
        if path.suffix == ".glb":
            meshes = trimesh.load_scene(path, process=False).geometry
            assert [name for name in meshes if name.startswith("Occupancy ·")] == ["Occupancy · Car"]
            assert meshes["Occupancy · Car"].bounds.tolist() == [[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]]


def test_voxel_lighting_preserves_metric_faces_and_respects_unknown_cells():
    labels = np.full((2, 1, 2), 17, dtype=np.uint8)
    labels[:, 0, 0] = 4
    labels[1, 0, 1] = 7
    valid = np.ones_like(labels, dtype=bool)
    bounds = (0, 0, -2, 0.4, 0.2, -1.6)
    batches = voxel_surface(labels, valid, bounds, free_class=17)
    top = next(batch for batch in batches if batch.normal[2] > 0)
    assert sum(len(batch.classes) for batch in batches) == 14
    # Only the two corners next to the raised cell are occluded.
    assert np.count_nonzero(top.light[top.classes == 4] < 255) == 2
    assert np.all(top.light[top.classes == 7] == 255)
    valid[1, 0, 1] = False
    batches = voxel_surface(labels, valid, bounds, free_class=17)
    assert sum(len(batch.classes) for batch in batches) == 10
    top = next(batch for batch in batches if batch.normal[2] > 0)
    np.testing.assert_allclose(top.quads[:, :, 2], -1.8)
    assert np.all(top.light == 255)


@pytest.mark.parametrize("enabled", [True, False])
def test_map_only_interactive_scene_handles_missing_lidar_and_low_scores(tmp_path, enabled):
    vectors = InstanceData(points=torch.tensor([[[0.0, 0], [5.0, 1]]]), labels=torch.tensor([0]))
    low_score = vectors.clone()
    low_score.scores = torch.tensor([0.1])
    paths = write_preview_scenes(
        tmp_path,
        vector_map=dict(gt_vectors=vectors, pred_vectors=low_score, bounds_xy=(-5, -5, 5, 5)),
        vis_det_map_3d=enabled,
    )
    if not enabled:
        assert set(paths) == {"ground_truth", "prediction"}
        return
    gt = trimesh.load_scene(paths["det_map_ground_truth"], process=False).geometry
    pred = trimesh.load_scene(paths["det_map_prediction"], process=False).geometry
    assert "Map · divider" in gt and "Map · divider" not in pred
    assert "LiDAR" not in gt and "LiDAR" not in pred
    assert "Reference plane" in gt


def _distributed_previews(rank, tmp_path):
    torch.distributed.init_process_group(
        "gloo", init_method=(tmp_path / "gloo").as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=30)
    )
    try:
        runner = _runner(tmp_path, 5)
        tracker = _tracker(strict=True)
        if rank:
            tracker._run = tracker._trackio = None
        tracker.before_val_epoch(runner)
        # Sample 0 is repeated by the second rank to pad an uneven partition.
        indices = (0, 2, 4) if rank == 0 else (1, 3, 0)
        tracker.after_val_iter(runner, 0, outputs=[_sample(i, rank) for i in indices])
        with patch("drivelab.engine.trackio_hook.render_occupancy_bev") as render:
            tracker.after_val_epoch(runner)
            assert render.call_count == (0 if rank else 5)
        assert not tracker._captured_val
        if rank == 0:
            tracker._run.log.assert_called_once()
            captions = tracker._run.log.call_args.args[0].values()
            for idx, caption in enumerate(captions):
                assert f"sample #{idx} (rank{idx % 2})" in caption
        # Initialization failure or a locked run must suppress capture on all ranks.
        tracker._run = None
        tracker.before_val_epoch(runner)
        assert not tracker._val_indices
        tracker.after_val_epoch(runner)
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="CPU Gloo unavailable")
def test_distributed_previews_only_render_once_on_rank_zero(tmp_path):
    torch.multiprocessing.spawn(_distributed_previews, args=(tmp_path,), nprocs=2)

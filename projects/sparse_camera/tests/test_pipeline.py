"""Camera-only data and configuration contracts without external data files."""

import numpy as np
import pytest
import torch
from mmengine.config import Config
from mmengine.logging import HistoryBuffer
from mmengine.registry import METRICS, TRANSFORMS

from projects.sparse_camera.engine.task_runner import configure_task_data
from projects.sparse_camera.tools.export_sparse_camera import CONFIG, read_weights


def test_export_accepts_plain_and_runner_checkpoints(tmp_path):
    weights = {"encoder.weight": torch.tensor([1.0, 2.0])}
    history = HistoryBuffer()
    history.update(0.25)
    checkpoint = dict(state_dict=weights, message_hub=dict(loss=history))
    for state in (weights, checkpoint):
        path = tmp_path / "epoch_1.pth"
        torch.save(state, path)
        torch.testing.assert_close(read_weights(path), weights)


def test_sparse_config_can_be_reloaded_without_registration_aliases(tmp_path):
    cfg = Config.fromfile(CONFIG)
    cfg.model.sparse_depth_head = None
    snapshot = tmp_path / "camera.py"
    configure_task_data(cfg).dump(snapshot)
    restored = configure_task_data(Config.fromfile(snapshot))
    assert restored.model.type == "projects.sparse_camera.models.sparse_camera.SparseCameraDetector"
    steps = [TRANSFORMS.build(step) for step in restored.train_pipeline]
    assert all(type(step).__module__.startswith(("projects.sparse_camera.", "mmdet3d.")) for step in steps)
    assert "points" not in steps[-1].keys
    assert not restored.train_dataloader.dataset.modality.use_lidar
    for metric in restored.val_evaluator:
        assert type(METRICS.build(metric)).__module__.startswith("projects.sparse_camera.evaluation.")


def test_packed_panobench_window_and_unknown_mask(tmp_path):
    cfg = Config.fromfile(CONFIG)
    cfg.occ_target.occ_root = str(tmp_path)
    loader = TRANSFORMS.build(cfg.occ_target)
    # The ROI starts at source index (149,149,0) and ends before (350,251,32).
    rows = np.array(
        [
            [148, 149, 0, 11000],
            [149, 149, 0, 4001],
            [349, 250, 31, 16001],
            [350, 250, 31, 11001],
            [150, 150, 17, 7001],
        ],
        dtype=np.uint16,
    )
    visible = np.ones((400, 400, 32), dtype=np.bool_)
    visible[150, 150, 17] = False
    scene = tmp_path / "scene"
    scene.mkdir()
    np.savez(
        scene / "frame.npz",
        occupancy=rows,
        valid_mask=np.packbits(visible),
        voxel_size=0.2,
        voxel_origin=(-40.0, -40.0, -2.0),
        volume_size=visible.shape,
    )
    sample = dict(token="frame", bev2ego=np.eye(4))
    labels = loader.annotations(sample)
    assert labels.dtype == torch.uint8 and labels.shape == (201, 102, 32)
    assert labels[0, 0, 0] == 1 and labels[-1, -1, -1] == 8 and labels[1, 1, 17] == 255
    assert labels.count_nonzero() == 3
    with pytest.raises(ValueError, match="keyframe ego"):
        loader.annotations(dict(sample, lidar_aug_matrix=np.diag([1.0, -1.0, 1.0, 1.0])))

# Copyright (c) OpenMMLab. All rights reserved.
import numpy as np
import pytest
import torch
from mmengine.config import Config
from projects.bevformer_pillars.datasets.occ_data import LoadPanoBenchNuScenes
from projects.bevformer_pillars.engine.task_runner import configure_task_data
from projects.bevformer_pillars.tests.helpers import CONFIG_DIR

from mmdet3d.registry import METRICS, MODELS, TRANSFORMS


@pytest.fixture
def panobench_config(tmp_path, monkeypatch):
    monkeypatch.setenv("PANOBENCH_OCC_ROOT", str(tmp_path))
    return Config.fromfile(CONFIG_DIR / "bevformer_pillars_r50_panobench_nuscenes_02m.py")


def test_panobench_joint_config(panobench_config, tmp_path):
    cfg = configure_task_data(panobench_config)
    assert cfg.model.bbox_head is not None and cfg.model.map_head is not None
    assert cfg.train_dataloader.batch_size == 4
    assert cfg.optim_wrapper.accumulative_counts == 5
    head = MODELS.build(cfg.model.occ_head)
    loader = TRANSFORMS.build(cfg.occ_target)
    assert loader.shape == (200, 100, 32)
    assert head.output_grid_range == loader.output_grid_range == (-10, -10, -2, 30, 10, 4.4)
    assert loader.axes[2][[0, -1]].tolist() == pytest.approx([-1.9, 4.3])
    assert head.num_classes == 17

    snapshot = tmp_path / "train_config.py"
    cfg.dump(snapshot)
    restored = configure_task_data(Config.fromfile(snapshot))
    pipeline = restored.train_dataloader.dataset.dataset.pipeline
    target_type = restored.occ_target.type
    assert isinstance(TRANSFORMS.build(restored.occ_target), LoadPanoBenchNuScenes)
    assert sum(step.type == target_type for step in pipeline) == 1
    for metrics in (restored.val_evaluator, restored.test_evaluator):
        assert len(metrics) == 3
        assert metrics[-1].target == restored.occ_target
        assert metrics[-1].free_class == 0

    restored.model.occ_head = None
    cfg = configure_task_data(restored)
    assert all(step.type != target_type for step in cfg.train_pipeline)
    assert len(cfg.val_evaluator) == len(cfg.test_evaluator) == 2


def test_panobench_packed_mask_semantics_and_metric(panobench_config, tmp_path):
    panobench_config.model.occ_head.roi_xy = (-0.4, -0.2, 0.2, 0.2)
    cfg = configure_task_data(panobench_config)
    loader = TRANSFORMS.build(cfg.occ_target)
    source_shape = (400, 400, 32)
    valid = np.zeros(source_shape, dtype=bool)
    # At +0.2 m X translation, target X indices 0, 1, 2 read source 197, 198, 199.
    valid[198, 199, [0, 31]] = True
    valid[199, 200, 4] = True  # Valid free space has no sparse row.
    scene = tmp_path / "scene-0001"
    scene.mkdir()
    np.savez_compressed(
        scene / "frame.npz",
        volume_size=source_shape,
        voxel_origin=(-40.0, -40.0, -2.0),
        voxel_size=np.float32(0.2),
        valid_mask=np.packbits(valid),
        occupancy=np.array(
            [[198, 199, 0, 4019], [198, 199, 31, 16000], [197, 200, 2, 5002]],
            dtype=np.uint16,
        ),
    )
    augmentation = np.eye(4)
    augmentation[0, 3] = 0.2
    sample = dict(token="frame", bev2ego=np.eye(4), lidar_aug_matrix=augmentation)
    expected = torch.full((3, 2, 32), 255, dtype=torch.uint8)
    expected[1, 0, 0], expected[1, 0, 31], expected[2, 1, 4] = 4, 16, 0
    torch.testing.assert_close(loader.annotations(sample), expected)

    metric = METRICS.build(cfg.occ_evaluator)
    pred = torch.zeros_like(expected)
    pred[1, 0, 0] = 4
    metric.process(None, [dict(sample, pred_occ_semantics=pred, occ_grid_range=loader.output_grid_range)])
    scores = metric.compute_metrics(metric.results)
    assert scores["mIoU"] == pytest.approx(0.5)
    assert scores["IoU/4"] == 1 and scores["IoU/16"] == 0
    assert scores["IoU/0"] == pytest.approx(0.5)

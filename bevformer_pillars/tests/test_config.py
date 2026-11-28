# Copyright (c) OpenMMLab. All rights reserved.
from itertools import product

import pytest

from mmdet3d.registry import TRANSFORMS
from mmengine.config import Config
from projects.bevformer_pillars import PointToPillars, SingleFrameBEVFormer
from projects.bevformer_pillars.datasets.occ_data import LoadOcc3D
from projects.bevformer_pillars.engine.task_runner import configure_task_data
from projects.bevformer_pillars.tests.helpers import BASE_CONFIG, OCC_CONFIG


def test_python_config_inheritance_and_dump(tmp_path, monkeypatch):
    monkeypatch.setenv("NUSCENES_ROOT", str(tmp_path))
    base = Config.fromfile(BASE_CONFIG)
    pretrained = Config.fromfile(
        BASE_CONFIG.with_name("bevformer_pillars_r50_nuscenes_pretrained.py")
    )
    detectors = Config.fromfile(
        BASE_CONFIG.with_name("bevformer_pillars_r50_nuscenes_bevformer_tiny.py")
    )
    assert base.model.view_transform.type is SingleFrameBEVFormer
    assert base.model.pillar_layer.type is PointToPillars
    assert detectors.model.data_preprocessor.voxel is False
    assert pretrained.model.view_transform.type is SingleFrameBEVFormer
    assert pretrained.val_dataloader.dataset.data_root == str(tmp_path)
    init_cfg = base.model.img_backbone.init_cfg
    assert init_cfg.checkpoint == "torchvision://resnet50"
    assert pretrained.model.img_backbone.init_cfg is None
    assert base.model.lidar_pretrained.checkpoint is None
    lidar_checkpoint = pretrained.model.lidar_pretrained.checkpoint
    assert lidar_checkpoint.endswith("191a3822.pth")
    assert detectors.model.lidar_pretrained.checkpoint == lidar_checkpoint
    assert detectors.model.camera_pretrained.checkpoint.endswith(
        "bevformer_tiny_epoch_24.pth"
    )
    assert pretrained.model.camera_pretrained.checkpoint == ("torchvision://resnet50")
    pretrained.merge_from_dict({"model.camera_pretrained.checkpoint": None})

    saved = tmp_path / "saved.py"
    pretrained.dump(saved)
    restored = Config.fromfile(saved)
    for config in (base, pretrained, detectors, restored):
        assert config.bev_resolution == 0.6
        assert config.model.img_neck.out_channels == 256
        assert config.model.view_transform.embed_dims == 256
        assert config.model.fusion_layer.in_channels == [256, 256]
        assert config.model.view_transform.bev_shape == [184, 100]
        assert config.model.pillar_layer.pillar_size == [0.30, 0.30]
        assert config.model.pts_middle_encoder.output_shape == [200, 368]
        assert (
            config.model.pillar_layer.point_cloud_range
            == config.model.view_transform.point_cloud_range
        )
        head = config.model.bbox_head
        for stage in (head.train_cfg, head.test_cfg, head.bbox_coder):
            assert stage.voxel_size[:2] == [0.6, 0.6]
            assert stage.out_size_factor == 1
    assert restored.model.camera_pretrained.checkpoint is None
    assigner = restored.model.bbox_head.train_cfg.assigner
    assert assigner.type == "HungarianAssigner3D"
    assert restored.optim_wrapper.type == "OptimWrapper"


@pytest.mark.parametrize("boxes,vectors,occ", list(product((False, True), repeat=3)))
def test_config_selects_only_enabled_targets_and_metrics(boxes, vectors, occ, tmp_path):
    cfg = Config.fromfile(OCC_CONFIG)
    if not boxes:
        cfg.model.pop("bbox_head")
    if not vectors:
        cfg.model.map_head = None
    if not occ:
        cfg.merge_from_dict({"model.occ_head": None})
    active = configure_task_data(cfg)
    snapshot = tmp_path / "tasks.py"
    active.dump(snapshot)
    assert (Config.fromfile(snapshot).model.get("occ_head") is not None) == occ
    outer = active.train_dataloader.dataset
    leaf = outer.get("dataset", outer)
    names = [c.type.__name__ for c in leaf.pipeline]
    metrics = [m.type.__name__ for m in active.val_evaluator]
    assert (getattr(outer.type, "__name__", outer.type) == "CBGSDataset") == boxes
    assert ("LoadAnnotations3D" in names) == ("EgoNuScenesMetric" in metrics) == boxes
    assert (
        ("LoadNuScenesMapVectors" in names) == ("VectorMapMetric" in metrics) == vectors
    )
    assert names.count("LoadOcc3D") == metrics.count("Occ3DMetric") == int(occ)
    assert ("gt_bboxes_3d" in leaf.pipeline[-1]["keys"]) == boxes
    if boxes and (vectors or occ):
        assert leaf.filter_empty_gt is False
    assert [m.type for m in active.test_evaluator] == [
        m.type for m in active.val_evaluator
    ]
    assert all(t.type is not LoadOcc3D for t in active.test_dataloader.dataset.pipeline)


@pytest.mark.parametrize(
    "roi_xy, resolution, shape",
    [
        ((-10, -10, 30, 10), 0.1, (400, 200, 16)),
        ((-6, -6, 6, 6), 0.2, (60, 60, 16)),
        (None, 0.1, (1104, 600, 16)),
        ((-10, -10, 30, 10), None, (67, 34, 16)),
    ],
)
def test_occupancy_roi_config_drives_training_and_evaluation(roi_xy, resolution, shape):
    cfg = Config.fromfile(OCC_CONFIG)
    assert (
        cfg.occ_target.output_resolution == cfg.model.occ_head.output_resolution == 0.1
    )
    assert cfg.model.occ_head.roi_xy == (-10, -10, 30, 10)
    assert cfg.to_key_ego in cfg.train_pipeline and cfg.to_key_ego in cfg.test_pipeline
    assert next(
        t.translation_std for t in cfg.train_pipeline if "translation_std" in t
    ) == [0.5, 0.5, 0.0]
    cfg.merge_from_dict(
        {
            "model.occ_head.roi_xy": roi_xy,
            "model.occ_head.output_resolution": resolution,
        }
    )
    cfg = configure_task_data(cfg)
    train_target = next(t for t in cfg.train_pipeline if t.type is LoadOcc3D)
    for target in (
        train_target,
        cfg.val_evaluator[-1].target,
        cfg.test_evaluator[-1].target,
    ):
        assert target.roi_xy == roi_xy and target.output_resolution == resolution
        loader = TRANSFORMS.build(target)
        assert loader.shape == shape
        assert loader.axes[2].tolist() == pytest.approx(
            [-0.8 + i * 0.4 for i in range(16)]
        )


def test_no_heads_skip_training_before_dataset_access(tmp_path):
    from mmengine.registry import RUNNERS

    cfg = Config.fromfile(OCC_CONFIG)
    cfg.model.pop("bbox_head")
    cfg.model.pop("map_head")
    cfg.model.pop("occ_head")
    cfg.work_dir = str(tmp_path / "work")
    cfg.train_dataloader.dataset.dataset.ann_file = str(tmp_path / "absent.pkl")
    cfg.log_level = "WARNING"
    runner = RUNNERS.build(cfg)
    assert runner.train() is runner.model

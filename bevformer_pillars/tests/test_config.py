# Copyright (c) OpenMMLab. All rights reserved.
from itertools import product

import pytest
from mmengine.config import Config
from projects.bevformer_pillars import PointToPillars, SingleFrameBEVFormer
from projects.bevformer_pillars.datasets.occ_data import LoadOcc3D
from projects.bevformer_pillars.engine.task_runner import configure_task_data
from projects.bevformer_pillars.tests.helpers import BASE_CONFIG, SINGLE_SCALE_CONFIG

from mmdet3d.registry import TRANSFORMS


def test_python_config_inheritance_and_dump(tmp_path, monkeypatch):
    monkeypatch.setenv("NUSCENES_ROOT", str(tmp_path))
    base = Config.fromfile(BASE_CONFIG)
    pretrained = Config.fromfile(BASE_CONFIG)
    pretrained.merge_from_dict(dict(pretrained="imagenet"))
    pretrained = configure_task_data(pretrained)
    detectors = Config.fromfile(SINGLE_SCALE_CONFIG)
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
    assert configure_task_data(restored).model.camera_pretrained.checkpoint is None
    assigner = restored.model.bbox_head.train_cfg.assigner
    assert assigner.type == "HungarianAssigner3D"
    assert restored.optim_wrapper.type == "OptimWrapper"


@pytest.mark.parametrize("boxes,vectors,occ", list(product((False, True), repeat=3)))
def test_config_selects_only_enabled_targets_and_metrics(boxes, vectors, occ, tmp_path, occ_cfg):
    cfg = occ_cfg
    if not boxes:
        cfg.model.pop("bbox_head")
    if not vectors:
        cfg.model.map_head = None
    if not occ:
        cfg.merge_from_dict({"enable_occ": False})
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
def test_occupancy_roi_config_drives_training_and_evaluation(roi_xy, resolution, shape, occ_cfg):
    cfg = occ_cfg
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


@pytest.mark.parametrize(
    "filename, head, transform, metric",
    [
        ("head_transfusion.py", "bbox_head", "LoadAnnotations3D", "EgoNuScenesMetric"),
        ("head_maptrv2.py", "map_head", "LoadNuScenesMapVectors", "VectorMapMetric"),
        ("head_flashocc.py", "occ_head", "LoadOcc3D", "Occ3DMetric"),
    ],
)
def test_single_task_config(filename, head, transform, metric):
    cfg = Config.fromfile(BASE_CONFIG.with_name(filename))
    active = configure_task_data(cfg)
    declared = cfg.to_dict()
    effective = active.to_dict()
    for key in ("model", "train_dataloader", "val_dataloader", "test_dataloader", "val_evaluator", "test_evaluator"):
        assert declared[key] == effective[key]
    heads = {name for name in ("bbox_head", "map_head", "occ_head") if active.model.get(name) is not None}
    assert heads == {head}
    dataset = active.train_dataloader.dataset
    pipeline = dataset.get("dataset", dataset).pipeline
    labels = {step.type.__name__ for step in pipeline}
    assert labels & {"LoadAnnotations3D", "LoadNuScenesMapVectors", "LoadOcc3D"} == {transform}
    for evaluator in (active.val_evaluator, active.test_evaluator):
        assert [item.type.__name__ for item in evaluator] == [metric]


def test_enable_occ_uses_overridden_head_template():
    cfg = Config.fromfile(BASE_CONFIG)
    cfg.merge_from_dict(
        {
            "enable_occ": True,
            "flashocc_head.roi_xy": (-6, -6, 6, 6),
            "flashocc_head.output_resolution": 0.2,
        }
    )

    active = configure_task_data(cfg)
    assert cfg.model.occ_head is None
    assert active.model.occ_head.in_channels == 512
    assert active.model.occ_head.roi_xy == (-6, -6, 6, 6)
    assert active.model.occ_head.output_resolution == 0.2
    target = TRANSFORMS.build(active.val_evaluator[-1].target)
    assert target.shape == (60, 60, 16)


def test_inconsistent_grid_declarations_report_expected_values():
    cfg = Config.fromfile(BASE_CONFIG)
    cfg.bev_resolution = 0.5
    # Source edits also update the input tuple during loading.
    cfg.resolved_bev_grid_inputs = (tuple(cfg.point_cloud_range), cfg.bev_resolution, tuple(cfg.pillar_size))
    with pytest.raises(ValueError, match=r"bev_shape=\[184, 100\], expected \[220, 120\]"):
        configure_task_data(cfg)


def test_grid_overrides_drive_model_and_data(tmp_path, occ_cfg):
    cfg = occ_cfg
    valid_range = [-12.0, -12.0, -1.2, 30.1, 12.0, 4.8]
    grid_range = [-12.0, -12.0, -1.2, 31.0, 12.0, 4.8]
    cfg.merge_from_dict(dict(point_cloud_range=valid_range, bev_resolution=0.5, pillar_size=[0.25, 0.2]))

    active = configure_task_data(cfg)
    model = active.model
    assert cfg.model.view_transform.bev_shape == [184, 100]
    assert model.view_transform.bev_shape == [86, 48]
    assert model.view_transform.point_cloud_range == grid_range
    assert model.pts_middle_encoder.output_shape == [120, 172]
    assert model.pts_voxel_encoder.voxel_size == [0.25, 0.2, 6.0]
    assert model.pillar_layer.valid_range == valid_range
    assert model.pillar_layer.point_cloud_range == grid_range
    assert model.bbox_head.train_cfg.grid_size == [48, 86, 1]
    assert model.bbox_head.test_cfg.grid_size == [86, 48, 1]
    assert model.bbox_head.bbox_coder.voxel_size == [0.5, 0.5]
    assert model.bbox_head.bbox_coder.post_center_range == valid_range
    assert model.map_head.bev_grid_range == grid_range
    assert model.occ_head.bev_shape == [86, 48]

    train = active.train_dataloader.dataset.dataset.pipeline
    steps = {step.type.__name__: step for step in train}
    assert steps["FilterLidarRange"].point_cloud_range == valid_range
    for name in ("LoadNuScenesMapVectors", "LoadOcc3D"):
        assert steps[name].point_cloud_range == valid_range
        assert steps[name].bev_grid_range == grid_range
        assert steps[name].bev_shape == [86, 48]
    for split in ("val", "test"):
        pipeline = active[f"{split}_dataloader"].dataset.pipeline
        point_filter = next(step for step in pipeline if step.type.__name__ == "FilterLidarRange")
        assert point_filter.point_cloud_range == valid_range
        metrics = {metric.type.__name__: metric for metric in active[f"{split}_evaluator"]}
        assert metrics["VectorMapMetric"].point_cloud_range == valid_range
        assert metrics["Occ3DMetric"].target.to_dict() == steps["LoadOcc3D"].to_dict()

    path = tmp_path / "resolved.py"
    active.dump(path)
    assert configure_task_data(Config.fromfile(path)).to_dict() == active.to_dict()


def test_no_heads_skip_training_before_dataset_access(tmp_path, occ_cfg):
    from mmengine.registry import RUNNERS

    cfg = occ_cfg
    cfg.model.pop("bbox_head")
    cfg.model.pop("map_head")
    cfg.model.pop("occ_head")
    cfg.work_dir = str(tmp_path / "work")
    cfg.train_dataloader.dataset.dataset.ann_file = str(tmp_path / "absent.pkl")
    cfg.log_level = "WARNING"
    runner = RUNNERS.build(cfg)
    assert runner.train() is runner.model

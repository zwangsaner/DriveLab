# Copyright (c) OpenMMLab. All rights reserved.
import numpy as np
import pytest
import torch
from mmengine.config import Config
from mmengine.registry import METRICS, MODELS, TRANSFORMS
from mmengine.structures import BaseDataElement, InstanceData

from mmdet3d.structures import Det3DDataSample, LiDARInstance3DBoxes, LiDARPoints
from projects.bevformer_pillars.datasets.occ_data import LoadPanoBenchNuScenes
from projects.bevformer_pillars.engine.task_runner import configure_task_data
from projects.bevformer_pillars.tests.helpers import CONFIG_DIR, build_small_model, image_meta
from projects.bevformer_pillars.tools.finetune_panobench import configure_finetuning
from projects.bevformer_pillars.tools.prepare_panobench_range import (
    configure_detection_window,
    regrid_view_weights,
)


@pytest.fixture
def panobench_config(tmp_path, monkeypatch):
    monkeypatch.setenv("PANOBENCH_OCC_ROOT", str(tmp_path))
    return Config.fromfile(CONFIG_DIR / "bevformer_pillars_r50_panobench_nuscenes_02m_driving.py")


def test_panobench_joint_config(panobench_config, tmp_path):
    for pipeline in (panobench_config.train_pipeline, panobench_config.test_pipeline):
        (point_filter,) = (step for step in pipeline if step.type.__name__ == "FilterLidarRange")
        assert point_filter.point_cloud_range == panobench_config.model.pillar_layer.valid_range
    cfg = configure_task_data(panobench_config)
    assert cfg.model.bbox_head is not None and cfg.model.map_head is not None
    assert cfg.train_dataloader.batch_size == 4
    assert cfg.optim_wrapper.accumulative_counts == 5
    head = MODELS.build(cfg.model.occ_head)
    loader = TRANSFORMS.build(cfg.occ_target)
    assert loader.shape == (201, 102, 32)
    assert head.output_grid_range == loader.output_grid_range == (-10.2, -10.2, -2, 30, 10.2, 4.4)
    assert head.bev_shape == (184, 100)
    assert head.conv_before_resize and head.final_conv[0].out_channels == 64
    assert head.input_xy == (slice(32, 101), slice(32, 68))
    assert head.resize == ((3, 3), None)
    assert head.sampling_grid is None and head.inner_xy is None
    assert loader.axes[0][[0, -1]].tolist() == pytest.approx([-10.1, 29.9])
    assert loader.axes[1][[0, -1]].tolist() == pytest.approx([-10.1, 10.1])
    assert loader.axes[2][[0, -1]].tolist() == pytest.approx([-1.9, 4.3])
    assert head.num_classes == len(cfg.occ_class_groups) == 9
    conv_shapes = []
    head.final_conv.register_forward_hook(lambda _, args, out: conv_shapes.append(out.shape))
    with torch.inference_mode():
        assert head(torch.zeros(1, 256, *head.bev_shape)).shape == (1, 201, 102, 32, 9)
    assert conv_shapes == [(1, 64, 34, 67)]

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
        assert metrics[-1].num_classes == head.num_classes
        assert metrics[-1].free_class == 0

    restored.model.occ_head = None
    cfg = configure_task_data(restored)
    assert all(step.type != target_type for step in cfg.train_pipeline)
    assert len(cfg.val_evaluator) == len(cfg.test_evaluator) == 2


def test_driving_occ_groups_match_training_targets_and_metrics(panobench_config, tmp_path):
    snapshot = tmp_path / "driving_config.py"
    panobench_config.dump(snapshot)
    cfg = configure_task_data(Config.fromfile(snapshot))

    target, = (
        step for step in cfg.train_dataloader.dataset.dataset.pipeline
        if step.type == cfg.occ_target.type
    )
    loader = TRANSFORMS.build(target)
    evaluator = METRICS.build(cfg.val_evaluator[-1])
    assert loader.class_groups == evaluator.loader.class_groups
    assert evaluator.num_classes == cfg.model.occ_head.num_classes == 9

    indices = np.stack((np.arange(200, 217), np.full(17, 200), np.zeros(17, dtype=int)), axis=1)
    valid = np.zeros(loader.src_shape, dtype=bool)
    valid[tuple(indices.T)] = True
    occupancy = np.column_stack((indices[1:], np.arange(1, 17) * 1000))
    occupancy = np.vstack((occupancy, [217, 200, 0, 4000]))  # Unobserved car.
    scene = tmp_path / "scene-0001"
    scene.mkdir()
    np.savez_compressed(
        scene / "frame.npz",
        volume_size=loader.src_shape,
        voxel_origin=loader.SOURCE_RANGE[:3],
        voxel_size=loader.SOURCE_STEP,
        valid_mask=np.packbits(valid),
        occupancy=occupancy,
    )
    sample = dict(scene_name="scene-0001", token="frame", bev2ego=np.eye(4))
    gt = loader(sample.copy())["gt_occ_semantics"]
    assert gt[gt != 255].tolist() == [0, 4, 3, 1, 1, 1, 3, 2, 4, 1, 1, 5, 7, 6, 7, 8, 8]
    evaluator.process(None, [dict(sample, pred_occ_semantics=gt.masked_fill(gt == 255, 0))])
    assert evaluator.compute_metrics(evaluator.results)["mIoU"] == 1


@pytest.mark.parametrize("split", ("val", "test"))
def test_preloaded_evaluation_targets_use_driving_classes_and_reach_metric(split, panobench_config, tmp_path):
    cfg = panobench_config
    dataset = cfg[f"{split}_dataloader"].dataset
    old_target = cfg.occ_target.copy()
    old_target.pop("class_groups")
    old_target["occ_root"] = str(tmp_path / split)
    dataset.pipeline = [*dataset.pipeline[:-1], cfg.map_target, old_target, dataset.pipeline[-1]]
    snapshot = tmp_path / "joint.py"
    cfg.dump(snapshot)
    cfg = configure_task_data(Config.fromfile(snapshot))

    pipeline = cfg[f"{split}_dataloader"].dataset.pipeline
    target = TRANSFORMS.build(pipeline[-2])
    evaluator = METRICS.build(cfg[f"{split}_evaluator"][-1])
    assert target.class_groups == evaluator.loader.class_groups == cfg.occ_class_groups
    assert target.occ_root == evaluator.loader.occ_root == tmp_path / split
    labels = torch.full(target.shape, 8, dtype=torch.uint8)
    vectors = InstanceData(labels=torch.tensor([1]))
    sample = TRANSFORMS.build(pipeline[-1])(dict(
        gt_occ_semantics=labels, gt_map_vectors=vectors, gt_map_mask=None,
    ))["data_samples"]
    assert sample.gt_map_vectors is vectors
    evaluator.process(None, [dict(gt_occ_semantics=sample.gt_occ_semantics, pred_occ_semantics=labels)])
    assert evaluator.compute_metrics(evaluator.results)["mIoU"] == 1


def test_sensor_height_covers_occ_without_extending_box_supervision(panobench_config):
    panobench_config.point_cloud_range[0] -= 0.6
    cfg = configure_task_data(panobench_config)
    bounds = [-30.6, -30, -2, 80, 30, 5.4]
    loader = TRANSFORMS.build(cfg.occ_target)
    head = MODELS.build(cfg.model.occ_head)
    assert loader.output_grid_range == head.output_grid_range == (-10.2, -10.2, -2, 30, 10.2, 4.4)
    assert loader.shape == (201, 102, 32)
    assert cfg.model.view_transform.point_cloud_range == cfg.model.pts_voxel_encoder.point_cloud_range
    assert cfg.model.view_transform.point_cloud_range[2::3] == [-2, 5.4]
    assert cfg.model.pts_voxel_encoder.voxel_size[2] == 7.4
    assert cfg.model.bbox_head.bbox_coder.post_center_range == cfg.point_cloud_range
    assert cfg.model.bbox_head.bbox_coder.post_center_range[2::3] == [-1, 5.4]
    xyz = torch.tensor([[0, 0, -1.75], [60, 0, 0], [0, 0, -2.1], [-31, 0, 0]])
    boxes = torch.cat((xyz, xyz.new_tensor([[1, 1, 1, 0]]).expand(len(xyz), -1)), dim=1)
    for split in ("train", "val", "test"):
        dataset = cfg[f"{split}_dataloader"].dataset
        leaf = dataset.get("dataset", dataset)
        (point_filter,) = (step for step in leaf.pipeline if step.type.__name__ == "FilterLidarRange")
        assert point_filter.point_cloud_range == bounds
        filtered = TRANSFORMS.build(point_filter)(dict(
            points=LiDARPoints(xyz.clone(), points_dim=3),
            gt_bboxes_3d=LiDARInstance3DBoxes(boxes),
            gt_labels_3d=np.arange(len(xyz)),
        ))
        torch.testing.assert_close(filtered["points"].tensor, xyz[:2])
        assert filtered["gt_labels_3d"].tolist() == [1]
    pillars, _, _ = MODELS.build(cfg.model.pillar_layer)([xyz])
    torch.testing.assert_close(pillars[:, 0], xyz[:2])


@pytest.mark.parametrize("height_prior_weight, max_offset, image_levels", [
    (0.0, 0.0, 1), (1.0, 0.0, 1), (0.0, 0.3, 1), (0.0, 0.0, 2),
])
def test_joint_prediction_shares_one_fused_bev(panobench_config, height_prior_weight, max_offset, image_levels):
    panobench_config.model.lidar_height_prior_weight = height_prior_weight
    panobench_config.model.lidar_height_max_offset = max_offset
    panobench_config.model.view_transform.num_image_levels = image_levels
    panobench_config.model.occ_head.roi_xy = (0.6, 0.6, 1.8, 1.2)
    model = build_small_model(panobench_config, 12, 8).eval()
    projection = np.array([[4, 0, 0, 24], [0, 4, 0, 16], [0, 0, 0, 1]])
    sample = Det3DDataSample(metainfo=image_meta([projection, projection], 64, 96))
    points = [torch.tensor([[0.4, 0.4, -1.5, 0.6, 0.0], [4.8, 3.0, 0, 0.6, 0.0]])]
    inputs = dict(imgs=torch.randn(1, 2, 3, 64, 96), points=points)
    seen = {}
    calls = []
    for module in (
        model.img_backbone, model.view_transform, model.pillar_layer, model.lidar_backbone, model.lidar_neck,
        model.fusion_layer.residual, model.fusion_layer,
    ):
        module.register_forward_hook(lambda module, *_: calls.append(module))
    model.perspective_head.register_forward_pre_hook(lambda _, args: seen.update(perspective_shape=args[0].shape))
    model.fusion_layer.residual.register_forward_hook(lambda _, args, output: seen.update(shared=output))
    model.bbox_head.register_forward_pre_hook(lambda _, args: seen.update(bbox=args[0][0]))
    model.map_head.register_forward_pre_hook(lambda _, args: seen.update(map=args[0]))
    model.occ_head.register_forward_pre_hook(lambda _, args: seen.update(occ=args[0]))
    with torch.inference_mode():
        (result,) = model(inputs, [sample], mode="predict")
    camera_and_pillars = [model.view_transform, model.pillar_layer]
    if height_prior_weight or max_offset:
        camera_and_pillars.reverse()
    assert calls == [
        model.img_backbone, *camera_and_pillars, model.lidar_backbone, model.lidar_neck,
        model.fusion_layer.residual, model.fusion_layer,
    ]
    assert seen["shared"].shape == (1, 256, 12, 8)
    assert seen["perspective_shape"] == (1, 2, 256, 8, 12)
    assert all(seen[name] is seen["shared"] for name in ("bbox", "map", "occ"))
    assert {"pred_instances_3d", "pred_map_vectors", "pred_occ_semantics"} <= set(result.keys())
    assert result.pred_occ_semantics.shape == (6, 3, 32)
    assert result.occ_grid_range == (0.6, 0.6, -2.0, 1.8, 1.2, 4.4)


def test_head_warmup_only_updates_occupancy(panobench_config, tmp_path):
    cfg = configure_finetuning(
        panobench_config, tmp_path / "source.pth", tmp_path,
        stage="head", max_iters=5, predictor_rms=256, seed=11,
    )
    assert cfg.train_dataloader.batch_size == 4 and cfg.optim_wrapper.accumulative_counts == 5
    assert cfg.train_cfg.max_iters == 5 and cfg.val_cfg is None
    assert cfg.optim_wrapper.type == "AmpOptimWrapper" and not cfg.resume

    cfg.model.occ_head.roi_xy = (0.0, 0.0, 1.8, 1.2)
    model = build_small_model(cfg, 12, 8).train()
    assert model.occ_head.training
    assert not any(module.training for module in (
        model.img_backbone, model.lidar_backbone, model.lidar_neck, model.fusion_layer, model.map_head,
    ))
    assert all(p.requires_grad == name.startswith("occ_head.") for name, p in model.named_parameters())
    model.eval().train()
    assert model.occ_head.training and not model.lidar_backbone.training

    shared = []
    model.fusion_layer.register_forward_hook(lambda _, args, result: shared.append(result))
    target = torch.zeros((*model.occ_head.full_occ_shape, model.occ_head.num_z), dtype=torch.uint8)
    projection = np.array([[4, 0, 0, 24], [0, 4, 0, 16], [0, 0, 0, 1]])
    sample = BaseDataElement(metainfo=image_meta([projection, projection], 64, 96), gt_occ_semantics=target)
    inputs = dict(imgs=torch.randn(1, 2, 3, 64, 96), points=[torch.tensor([[0.5, 0.5, 0.0, 0.6, 0.0]])])
    losses = model.loss(inputs, [sample])
    assert set(losses) == {"occ.loss_ce"}
    losses["occ.loss_ce"].backward()
    assert len(shared) == 1 and not shared[0].requires_grad
    assert model.occ_head.predictor[-1].weight.grad.norm() > 0


def test_detection_window_preserves_map_and_occ_ranges(panobench_config):
    original = configure_task_data(panobench_config)
    det_range = list(original.point_cloud_range)
    det_range[0] -= 6.0
    det_range[3] = original.bev_grid_range[3] - 12.0
    cfg = configure_task_data(configure_detection_window(original, det_range))
    nx, ny = original.bev_shape
    assert cfg.model.head_bev_windows == {
        "bbox_head": ((0, nx - 10), (0, ny)),
        "map_head": ((10, nx + 10), (0, ny)),
    }
    assert cfg.model.bbox_head.bbox_coder.post_center_range == det_range
    assert cfg.model.bbox_head.train_cfg.grid_size == [ny, nx - 10, 1]
    assert cfg.model.map_head == original.model.map_head
    assert cfg.val_evaluator[1] == original.val_evaluator[1]
    crop, = (s for s in cfg.train_pipeline if "FilterLidarRange" in str(s.type))
    assert crop.box_point_cloud_range == det_range
    assert crop.point_cloud_range == cfg.model.pillar_layer.valid_range
    y = (det_range[1] + det_range[4]) / 2
    z = (det_range[2] + det_range[5]) / 2
    xyz = torch.tensor([[det_range[0] + 1, y, z], [det_range[3] + 1, y, z]])
    boxes = torch.cat((xyz, xyz.new_tensor([[1, 1, 1, 0]]).expand(2, -1)), dim=1)
    filtered = TRANSFORMS.build(crop)(dict(
        points=LiDARPoints(xyz.clone(), points_dim=3),
        gt_bboxes_3d=LiDARInstance3DBoxes(boxes),
        gt_labels_3d=np.array([0, 1]),
    ))
    assert len(filtered["points"]) == 2 and filtered["gt_labels_3d"].tolist() == [0]
    old_labels = TRANSFORMS.build(original.occ_target)
    new_labels = TRANSFORMS.build(cfg.occ_target)
    assert old_labels.shape == new_labels.shape
    assert old_labels.output_grid_range == new_labels.output_grid_range


def test_head_bev_windows_slice_xy_and_keep_gradients(panobench_config):
    panobench_config.model.head_bev_windows = {
        "bbox_head": ((0, 8), (1, 7)),
        "map_head": ((2, 12), (0, 6)),
    }
    model = build_small_model(panobench_config, 12, 8)
    bev = torch.arange(96.0).reshape(1, 1, 12, 8).requires_grad_()
    (det,) = model._features_for_head("bbox_head", (bev,))
    vectors = model._features_for_head("map_head", (bev,))
    torch.testing.assert_close(det, bev[..., :8, 1:7])
    torch.testing.assert_close(vectors, bev[..., 2:, :6])
    assert model._features_for_head("occ_head", (bev,)) is bev
    (det.sum() + vectors.sum()).backward()
    assert bev.grad[0, 0, 3, 2] == 2 and bev.grad[0, 0, 0, 0] == 0


def test_bev_embeddings_transfer_by_physical_position():
    state = {
        "view_transform.query.weight": torch.arange(4).reshape(4, 1),
        "view_transform.col_pos.weight": torch.tensor([[10], [11]]),
        "view_transform.row_pos.weight": torch.tensor([[20], [21]]),
    }
    original = dict(bev_shape=(2, 2), point_cloud_range=(0.0, 0.0))
    enlarged = dict(bev_shape=(3, 3), point_cloud_range=(-0.6, -0.6))
    weights = regrid_view_weights(state, original, enlarged, 0.6)
    query = weights["view_transform.query.weight"].reshape(3, 3)
    torch.testing.assert_close(query[1:, 1:], state["view_transform.query.weight"].reshape(2, 2))
    assert query[0, 2] == 1 and query[2, 0] == 2
    assert weights["view_transform.col_pos.weight"].flatten().tolist() == [10, 10, 11]
    assert weights["view_transform.row_pos.weight"].flatten().tolist() == [20, 20, 21]


def test_occ_gradient_scale_only_affects_shared_bev(panobench_config, monkeypatch):
    panobench_config.model.trainable_modules = ("occ_head",)
    panobench_config.model.occ_head.roi_xy = (0.0, 0.0, 1.8, 1.2)
    model = build_small_model(panobench_config, 12, 8).train()
    bev = torch.randn((1, 256, *model.occ_head.bev_shape), requires_grad=True)
    monkeypatch.setattr(model, "extract_feat", lambda *_: (bev,))
    inputs = dict(imgs=torch.empty(1, 2, 3, 64, 96))
    target = torch.zeros((*model.occ_head.full_occ_shape, model.occ_head.num_z), dtype=torch.uint8)
    sample = BaseDataElement(gt_occ_semantics=target)
    parameters = (bev, model.occ_head.predictor[-1].weight)

    original = model.loss(inputs, [sample])["occ.loss_ce"]
    shared, head = torch.autograd.grad(original, parameters)
    model.occ_bev_grad_scale = 2.0
    reweighted = model.loss(inputs, [sample])["occ.loss_ce"]
    new_shared, new_head = torch.autograd.grad(reweighted, parameters)
    torch.testing.assert_close(reweighted, original)
    torch.testing.assert_close(new_shared, 2 * shared)
    torch.testing.assert_close(new_head, head)


def test_panobench_packed_mask_semantics_and_metric(panobench_config, tmp_path):
    panobench_config.model.occ_head.roi_xy = (-0.4, -0.2, 0.2, 0.2)
    panobench_config.model.occ_head.upsample_aligned_roi = False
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
    # Source IDs 4 and 16 map to motor_vehicle and static_obstacle.
    expected[1, 0, 0], expected[1, 0, 31], expected[2, 1, 4] = 1, 8, 0
    torch.testing.assert_close(loader.annotations(sample), expected)

    metric = METRICS.build(dict(cfg.occ_evaluator, report_foreground_recall=True))
    pred = torch.zeros_like(expected)
    pred[1, 0, 0] = 1
    metric.process(None, [dict(sample, pred_occ_semantics=pred, occ_grid_range=loader.output_grid_range)])
    scores = metric.compute_metrics(metric.results)
    assert scores["mIoU"] == pytest.approx(0.5)
    assert scores["foreground_recall"] == pytest.approx(0.5)
    assert scores["IoU/1"] == 1 and scores["IoU/8"] == 0
    assert scores["IoU/0"] == pytest.approx(0.5)

# Copyright (c) OpenMMLab. All rights reserved.
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from mmdet3d.registry import DATASETS, MODELS
from mmdet3d.structures import Det3DDataSample, LiDARInstance3DBoxes
from mmengine.config import Config
from mmengine.dataset import Compose, pseudo_collate
from mmengine.structures import InstanceData, PixelData
from projects.bevformer_pillars.models.encoders.view_transform import (
    project_reference_points,
)
from projects.bevformer_pillars.tests.helpers import (
    OCC_CONFIG,
    SINGLE_SCALE_CONFIG,
    build_small_model,
    image_meta,
)


@pytest.mark.parametrize("with_positive", [False, True])
def test_empty_box_frame_contributes_to_joint_loss(with_positive):
    cfg = Config.fromfile(SINGLE_SCALE_CONFIG)
    cfg.model.occ_head.roi_xy = None
    model = build_small_model(cfg, 12, 8)
    proj = np.array([[7, 0, 0, 16], [0, 7, 0, 8], [0, 0, 0, 1.0]])
    samples = []
    for has_box in [False, True] if with_positive else [False]:
        sample = Det3DDataSample(metainfo=image_meta([proj, proj], 64, 96))
        boxes = torch.tensor([[2.0, 1.0, -1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]])[
            : int(has_box)
        ]
        sample.gt_instances_3d = InstanceData(
            bboxes_3d=LiDARInstance3DBoxes(boxes, box_dim=9),
            labels_3d=torch.zeros(len(boxes), dtype=torch.long),
        )
        sample.gt_map_vectors = InstanceData(
            points=torch.tensor([[[0.5, 1.0], [1.0, 1.0], [1.5, 1.0], [2.0, 1.0]]]),
            labels=torch.tensor([0]),
            closed=torch.tensor([False]),
        )
        sample.gt_map_mask = PixelData(data=torch.zeros(1, 8, 12))
        sample.gt_occ_semantics = torch.full((72, 48, 16), 17, dtype=torch.uint8)
        samples.append(sample)
    inputs = dict(
        imgs=torch.randn(len(samples), 2, 3, 64, 96),
        points=[torch.tensor([[1.0, 1.0, 0.0, 1.0, 0.0]]) for _ in samples],
    )
    losses = model(inputs, samples, mode="loss")
    assert losses["loss_heatmap"] > 0 and losses["layer_-1_loss_cls"] > 0
    assert bool(losses["layer_-1_loss_bbox"] > 0) == with_positive
    sum(v for k, v in losses.items() if "loss" in k).backward()
    for module in (
        model.bbox_head.heatmap_head,
        model.map_head.seg,
        model.occ_head.predictor,
    ):
        assert any(
            p.grad is not None and p.grad.isfinite().all() and p.grad.abs().max() > 0
            for p in module.parameters()
        )


def test_detection_loss_backward_and_prediction(cfg):
    model = build_small_model(cfg, 12, 8)
    assert model.fusion_layer[0].weight.shape == (256, 512, 3, 3)
    proj = np.array([[7, 0, 0, 16], [0, 7, 0, 8], [0, 0, 0, 1.0]])
    items = []
    for i in range(2):
        data_sample = Det3DDataSample(metainfo=image_meta([proj, proj], 60, 80))
        data_sample.gt_instances_3d = InstanceData(
            bboxes_3d=LiDARInstance3DBoxes(
                torch.tensor([[6.3, 1.5, -1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]]),
                box_dim=9,
            ),
            labels_3d=torch.tensor([0]),
        )
        line = torch.tensor([[[0.5, 1.0], [1.0, 1.0], [1.5, 1.0], [2.0, 1.0]]])
        data_sample.gt_map_vectors = InstanceData(
            points=line[:i],
            labels=torch.zeros(i, dtype=torch.long),
            closed=torch.zeros(i, dtype=torch.bool),
        )
        data_sample.gt_map_mask = PixelData(data=torch.zeros(1, 8, 12))
        points = torch.rand(64, 5)
        points[:, :2] *= torch.tensor([12, 8]) * cfg.bev_resolution
        items.append(
            dict(
                inputs=dict(
                    img=torch.randint(256, (2, 3, 60, 80), dtype=torch.uint8),
                    points=points,
                ),
                data_samples=data_sample,
            )
        )
    raw = pseudo_collate(items)
    batch = model.data_preprocessor(raw, training=True)
    assert "points" in batch["inputs"] and "voxels" not in batch["inputs"]
    losses = model(**batch, mode="loss")
    assert {
        "map.loss_cls",
        "map.loss_pts",
        "map.loss_dir",
        "map.loss_bev_seg",
        "map.d0.one2many.loss_pts",
    } <= losses.keys()
    loss = sum(value for name, value in losses.items() if "loss" in name)
    assert torch.isfinite(loss)
    loss.backward()
    for module in (
        model.img_backbone,
        model.img_neck,
        model.view_transform.layers[0].cross_attn.offsets,
        model.pts_voxel_encoder,
        model.pillar_downsample,
        model.bbox_head,
        model.map_head.project,
        model.map_head.layers[-1].reg,
    ):
        assert any(
            p.grad is not None
            and torch.isfinite(p.grad).all()
            and p.grad.abs().max() > 0
            for p in module.parameters()
        )
    model.eval()
    with torch.no_grad():
        outputs = model(**batch, mode="tensor")
        tensor = outputs["detection"]
        assert outputs["map"]["points"].shape == (2, 2, 4, 4, 2)
        assert tensor[0][0]["dense_heatmap"].shape == (2, 10, 12, 8)
        instances = [s.gt_instances_3d for s in batch["data_samples"]]
        heatmap = model.bbox_head.get_targets(instances, tensor[0])[-1]
        assert heatmap[:, 0, 10, 2].eq(1).all()
        preds = model.test_step(raw)
        assert len(preds) == 2
        assert all(p.pred_map_vectors.points.shape == (4, 4, 2) for p in preds)
        assert all(
            torch.isfinite(p.pred_instances_3d.bboxes_3d.tensor).all() for p in preds
        )


def test_single_scale_heads_share_one_bev(tmp_path):
    cfg = Config.fromfile(SINGLE_SCALE_CONFIG)
    cfg.model.occ_head.roi_xy = (0.6, 1.2, 3.6, 3.6)
    saved = tmp_path / "single_scale.py"
    cfg.dump(saved)
    model = build_small_model(Config.fromfile(saved), 12, 8).eval()
    assert isinstance(model.pts_neck, torch.nn.Identity)
    convs = [m for m in model.pts_backbone.modules() if isinstance(m, torch.nn.Conv2d)]
    assert len(convs) == 2
    for conv in convs:
        assert conv.in_channels == conv.out_channels == 256
        assert conv.kernel_size == (3, 3) and conv.stride == (1, 1)

    projection = np.array([[7, 0, 0, 16], [0, 7, 0, 8], [0, 0, 0, 1.0]])
    sample = Det3DDataSample(metainfo=image_meta([projection, projection], 64, 96))
    inputs = dict(
        imgs=torch.zeros(1, 2, 3, 64, 96),
        points=[torch.tensor([[2.0, 1.0, 0.0, 0.5, 0.0]])],
    )
    with torch.no_grad():
        outputs = model(inputs, [sample], mode="tensor")
        pred = model(inputs, [sample], mode="predict")[0]
    assert outputs["detection"][0][0]["dense_heatmap"].shape == (1, 10, 12, 8)
    assert outputs["map"]["points"].shape == (2, 1, 4, 4, 2)
    assert outputs["occ"].shape == (1, 30, 24, 16, 18)
    assert pred.pred_occ_semantics.shape == (30, 24, 16)
    assert pred.metainfo["occ_grid_range"] == (0.6, 1.2, -5, 3.6, 3.6, 3)


def test_default_model_on_nuscenes_demo(cfg):
    # The MMDetection3D checkout includes one annotated six-view frame.
    root = Path(find_spec("projects.BEVFusion.bevfusion").origin).parents[3]
    demo = root / "demo" / "data" / "nuscenes"
    annotations = list(demo.glob("*.pkl"))
    if not annotations:
        pytest.skip("MMDetection3D nuScenes demo assets are unavailable")
    dataset_cfg = deepcopy(cfg.val_dataloader.dataset)
    dataset_cfg.update(
        data_root=str(demo),
        ann_file=annotations[0].name,
        data_prefix={k: "" for k in cfg.data_prefix},
    )
    dataset = DATASETS.build(dataset_cfg)

    train_dataset = DATASETS.build(dict(dataset_cfg, test_mode=False))
    data = Compose(cfg.train_pipeline[:4])(train_dataset.get_data_info(0))
    raw_centres = data["gt_bboxes_3d"].gravity_center.clone()
    data = Compose(cfg.train_pipeline[4:7])(data)
    assert data["bev_frame"] == "ego" and data["bev_reference_sensor"] == "LIDAR_TOP"
    np.testing.assert_array_equal(data["bev2ego"], np.eye(4))
    centres = data["gt_bboxes_3d"].gravity_center
    refs = torch.cat((centres, torch.ones_like(centres[:, :1])), -1)[:, None]
    canvas = data["img_shape"]
    assert canvas == (448, 768)
    np.testing.assert_array_equal(data["view_shapes"], np.tile(canvas, (6, 1)))
    uv, visible, _ = project_reference_points(refs, [data], canvas)
    raw = np.c_[raw_centres.numpy(), np.ones(len(raw_centres))]
    assert visible.any()
    for n, name in enumerate(cfg.cameras):
        camera = data["images"][name]
        if name == "CAM_FRONT":
            # Native LIDAR_TOP +y points along the front camera's depth axis.
            assert np.asarray(camera["lidar2cam"])[2, 1] > 0.95
        camera_xyz = raw @ np.array(camera["lidar2cam"]).T
        pixels = camera_xyz[:, :3] @ np.array(camera["cam2img"]).T
        h, w = data["view_shapes"][n]
        with Image.open(camera["img_path"]) as original:
            sx, sy = 800 / original.width, 450 / original.height
        edges = (pixels[:, :2] / pixels[:, 2:] + 0.5) * [sx, sy] - [16, 2]
        if data["img_aug_matrix"][n, 0, 0] < 0:
            edges[:, 0] = w - edges[:, 0]
        keep = (pixels[:, 2] > 1e-5) & (edges >= 0).all(1) & (edges < [w, h]).all(1)
        np.testing.assert_array_equal(visible[0, n, :, 0].numpy(), keep)
        np.testing.assert_allclose(
            uv[0, n, keep, 0].numpy() * canvas[::-1], edges[keep], rtol=0, atol=1e-3
        )

    model_cfg = deepcopy(cfg.model)
    model_cfg.img_backbone.init_cfg = None
    model = MODELS.build(model_cfg).eval()
    train_sample = Compose([cfg.test_pipeline[-1]])(data)
    assert train_sample["data_samples"].timestamp == data["timestamp"]
    train_inputs = model.data_preprocessor(
        pseudo_collate([train_sample]), training=True
    )
    assert train_inputs["inputs"]["imgs"].shape == (1, 6, 3, 448, 768)
    assert isinstance(model.pillar_resampler, torch.nn.Identity)
    conv = model.pillar_downsample[0]
    assert conv.kernel_size == conv.stride == (2, 2) and conv.padding == (0, 0)
    corners = model.view_transform.reference_points[[0, -1], 0, :2]
    torch.testing.assert_close(corners, torch.tensor([[-29.7, -29.7], [80.1, 29.7]]))
    # Four physical pillar centres cover camera query (ix=50, iy=75).
    xy = torch.tensor([[0.15, 15.15], [0.45, 15.15], [0.15, 15.45], [0.45, 15.45]])
    points = torch.cat((xy, torch.zeros(4, 3)), dim=1)
    _, _, coords = model.pillar_layer([points])
    assert coords[:, 2:].tolist() == [[150, 100], [150, 101], [151, 100], [151, 101]]
    query_xy = model.view_transform.reference_points[75 * 184 + 50, :, :2]
    torch.testing.assert_close(query_xy, xy.mean(0).expand_as(query_xy))
    fusion_shapes = []
    model.fusion_layer.register_forward_pre_hook(
        lambda _, args: fusion_shapes.extend([tuple(t.shape) for t in args[0]])
    )
    image_shapes = []
    model.img_backbone.register_forward_pre_hook(
        lambda _, args: image_shapes.append(tuple(args[0].shape))
    )
    with torch.inference_mode():
        result = model.test_step(pseudo_collate([dataset[0]]))
    assert image_shapes == [(6, 3, 448, 768)]
    assert fusion_shapes == [(1, 256, 184, 100), (1, 256, 184, 100)]
    assert torch.isfinite(result[0].pred_instances_3d.bboxes_3d.tensor).all()
    assert result[0].pred_map_vectors.points.shape == (50, 20, 2)
    assert torch.isfinite(result[0].pred_map_vectors.points).all()


@pytest.mark.parametrize(
    "enabled",
    [
        (),
        ("bbox_head",),
        ("map_head",),
        ("occ_head",),
        ("bbox_head", "occ_head"),
        ("map_head", "occ_head"),
        ("bbox_head", "map_head", "occ_head"),
    ],
)
def test_model_optional_heads_without_inactive_labels(cfg, enabled, monkeypatch):
    config = Config.fromfile(OCC_CONFIG)
    for name in ("bbox_head", "map_head", "occ_head"):
        if name not in enabled:
            config.model.pop(name)
    model = build_small_model(config, 12, 8).eval()
    feature = torch.randn(1, 512, 12, 8, requires_grad=True)
    monkeypatch.setattr(model, "extract_feat", lambda *args: [feature])
    s = Det3DDataSample(metainfo={"box_type_3d": LiDARInstance3DBoxes})
    if "bbox_head" in enabled:
        s.gt_instances_3d = InstanceData(
            bboxes_3d=LiDARInstance3DBoxes(
                torch.tensor([[3.0, 2.0, -1.0, 1.0, 2.0, 1.0, 0.0, 0.0, 0.0]]),
                box_dim=9,
            ),
            labels_3d=torch.tensor([0]),
        )
    if "map_head" in enabled:
        s.gt_map_mask = PixelData(data=torch.zeros(1, 8, 12))
        s.gt_map_vectors = InstanceData(
            points=torch.zeros(0, 4, 2),
            labels=torch.zeros(0, dtype=torch.long),
            closed=torch.zeros(0, dtype=torch.bool),
        )
    if "occ_head" in enabled:
        s.gt_occ_semantics = torch.randint(18, (72, 48, 16), dtype=torch.uint8)
    if enabled:
        losses = model.loss({}, [s])
        assert any(k.startswith("map.") for k in losses) == ("map_head" in enabled)
        assert ("occ.loss_ce" in losses) == ("occ_head" in enabled)
        assert any(k.startswith("loss") or k.startswith("layer_") for k in losses) == (
            "bbox_head" in enabled
        )
        sum(v for k, v in losses.items() if "loss" in k).backward()
        assert torch.isfinite(feature.grad).all() and feature.grad.abs().max() > 0
    else:
        with pytest.raises(ValueError, match="at least one"):
            model.loss({}, [s])
    with torch.no_grad():
        pred = model.predict({}, [s])[0]
        assert ("pred_instances_3d" in pred) == ("bbox_head" in enabled)
        assert ("pred_map_vectors" in pred) == ("map_head" in enabled)
        assert ("pred_occ_semantics" in pred) == ("occ_head" in enabled)
        raw = model._forward({}, [s])
        if enabled == ("bbox_head",):
            assert isinstance(raw, (tuple, list))
        else:
            assert set(raw) == {
                key
                for name, key in (
                    ("bbox_head", "detection"),
                    ("map_head", "map"),
                    ("occ_head", "occ"),
                )
                if name in enabled
            }

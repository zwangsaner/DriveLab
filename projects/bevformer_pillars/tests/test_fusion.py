# Copyright (c) OpenMMLab. All rights reserved.
from copy import deepcopy
from os import getenv
from pathlib import Path

import numpy as np
import pytest
import torch
from mmengine.config import Config
from mmengine.dataset import Compose, pseudo_collate
from mmengine.registry import DATASETS, MODELS
from mmengine.structures import InstanceData, PixelData
from PIL import Image
from torch.nn import functional as F

from mmdet3d.structures import Det3DDataSample, LiDARInstance3DBoxes
from projects.bevformer_pillars.datasets.transforms import FilterLidarRange, ToKeyEgo
from projects.bevformer_pillars.models.encoders import view_transform
from projects.bevformer_pillars.models.encoders.image_fpn import GeneralizedLSSFPN
from projects.bevformer_pillars.models.encoders.view_transform import (
    project_reference_points,
)
from projects.bevformer_pillars.models.fusion import SqueezeExcitation
from projects.bevformer_pillars.tests.helpers import (
    SINGLE_SCALE_CONFIG,
    build_small_model,
    image_meta,
)


@pytest.mark.parametrize("no_norm_on_lateral", [False, True])
def test_fpn_projects_coarse_features_before_resize(monkeypatch, no_norm_on_lateral):
    neck = GeneralizedLSSFPN(
        in_channels=[3, 5, 7],
        out_channels=4,
        num_outs=2,
        no_norm_on_lateral=no_norm_on_lateral,
        upsample_cfg=dict(mode="bilinear", align_corners=False),
    ).double()
    reference = deepcopy(neck)
    generator = torch.Generator().manual_seed(11)
    inputs = [
        torch.randn(2, channels, height, width, generator=generator, dtype=torch.double, requires_grad=True)
        for channels, height, width in ((3, 9, 11), (5, 5, 6), (7, 3, 4))
    ]
    reference_inputs = [level.detach().clone().requires_grad_() for level in inputs]
    expected = list(reference_inputs)
    for index in (1, 0):
        coarse = F.interpolate(expected[index + 1], size=expected[index].shape[-2:], **reference.upsample_cfg)
        merged = reference.lateral_convs[index](torch.cat([expected[index], coarse], dim=1))
        expected[index] = reference.fpn_convs[index](merged)
    expected = tuple(expected[:-1])

    resized_channels = []
    interpolate = F.interpolate

    def record_interpolate(features, *args, **kwargs):
        resized_channels.append(features.size(1))
        return interpolate(features, *args, **kwargs)

    monkeypatch.setattr(F, "interpolate", record_interpolate)
    actual = neck(inputs)
    assert resized_channels == [4, 4]
    torch.testing.assert_close(actual, expected)
    sum(level.square().mean() for level in actual).backward()
    sum(level.square().mean() for level in expected).backward()
    for actual_input, reference_input in zip(inputs, reference_inputs):
        torch.testing.assert_close(actual_input.grad, reference_input.grad)
    for param, reference_param in zip(neck.parameters(), reference.parameters()):
        torch.testing.assert_close(param.grad, reference_param.grad)


@pytest.mark.parametrize(("start", "end"), [(1, -1), (0, 2)])
def test_fpn_uses_selected_backbone_levels(start, end):
    channels = [2, 3, 4, 5]
    inputs = [torch.randn(1, c, 16 >> i, 16 >> i) for i, c in enumerate(channels)]
    stop = len(channels) if end == -1 else end + 1
    neck = GeneralizedLSSFPN(channels, 4, 2, start_level=start, end_level=end).eval()
    reference = GeneralizedLSSFPN(channels[start:stop], 4, 2).eval()
    reference.load_state_dict(neck.state_dict(), strict=True)
    torch.testing.assert_close(neck(inputs), reference(inputs[start:stop]))


@pytest.mark.parametrize("extent_x", [1.0, 0.7])
def test_dual_scale_spatial_attention_shares_eight_points(monkeypatch, extent_x):
    calls = []
    sample = view_transform.multi_scale_deformable_attn_pytorch

    def record(value, shapes, locations, weights):
        calls.append((value.shape, shapes.tolist(), locations.detach(), weights.detach()))
        return sample(value, shapes, locations, weights)

    monkeypatch.setattr(view_transform, "multi_scale_deformable_attn_pytorch", record)
    attention = view_transform.SpatialCrossAttention(8, heads=2, points=8, heights=4, num_levels=2)
    with torch.no_grad():
        attention.offsets.bias.reshape(2, 8, 2).copy_(torch.tensor([1.0, 0.0]))
        attention.value_proj.weight.copy_(torch.eye(8))
        attention.value_proj.bias.zero_()
        attention.output_proj.weight.copy_(torch.eye(8))
    levels = torch.ones(1, 1, 8, 6, 8, requires_grad=True), torch.full((1, 1, 8, 3, 4), 5.0, requires_grad=True)
    query = torch.zeros(1, 2, 8)
    uv = torch.full((1, 1, 2, 4, 2), 0.5)
    visible = torch.ones(1, 1, 2, 4, dtype=torch.bool)
    actual = attention(query, levels, uv, visible, torch.tensor([[[extent_x, 1.0]]]))

    (value_shape, shapes, locations, weights), = calls
    assert value_shape == (1, 60, 2, 4)
    assert shapes == [[6, 8], [3, 4]]
    assert locations.shape == (1, 2, 2, 2, 4, 2)
    assert weights.shape == locations.shape[:-1]
    torch.testing.assert_close(weights.sum(dim=(-2, -1)), torch.ones(1, 2, 2))
    torch.testing.assert_close(locations[..., 0, :, 0], torch.full((1, 2, 2, 4), 0.625))
    if extent_x == 1.0:
        torch.testing.assert_close(locations[..., 1, :, 0], torch.full((1, 2, 2, 4), 0.75))
        torch.testing.assert_close(weights, torch.full_like(weights, 0.125))
        torch.testing.assert_close(actual, torch.full_like(query, 3.0))
    else:
        assert not weights[..., 1, :].any()
        torch.testing.assert_close(weights[..., 0, :], torch.full((1, 2, 2, 4), 0.25))
        torch.testing.assert_close(actual, torch.ones_like(query))
    actual.sum().backward()
    assert levels[0].grad.abs().sum() > 0
    assert bool(levels[1].grad.abs().sum() > 0) == (extent_x == 1.0)


@pytest.mark.parametrize("num_levels, with_bias", [(1, False), (2, True)])
def test_spatial_attention_matches_independent_camera_outputs_and_gradients(num_levels, with_bias):
    rng = torch.Generator().manual_seed(123)
    attention = view_transform.SpatialCrossAttention(8, heads=2, points=4, heights=2, num_levels=num_levels)
    with torch.no_grad():
        for projection in (attention.weights, attention.offsets):
            projection.weight.uniform_(-0.025, 0.025, generator=rng)
            projection.bias.zero_()
    query = torch.randn(5, 3, 8, generator=rng).transpose(0, 1).requires_grad_()
    images = tuple(
        torch.randn(3, 3, 8, h, w, generator=rng, requires_grad=True)
        for h, w in [(6, 8), (3, 4)][:num_levels]
    )
    uv = torch.empty(3, 3, 5, 2, 2).uniform_(0.35, 0.65, generator=rng).requires_grad_()
    bias = torch.randn(3, 5, 2, generator=rng, requires_grad=True) if with_bias else None
    extent = torch.ones(3, 3, 2)
    visible = torch.zeros(3, 3, 5, 2, dtype=torch.bool)
    visible[0, 0, :3] = True
    visible[0, 1, 1:4] = True
    visible[0, 1, 2, 0] = False
    visible[1, 2, 2:] = True

    prepared = attention.prepare_inputs(images, uv, visible, extent) if with_bias else None
    actual = attention(query, images, uv, visible, extent, bias, prepared=prepared)
    # Each visible query has an in-bounds sampling point. Average its independent camera outputs.
    expected = []
    for b in range(len(query)):
        camera_outputs = []
        for n in range(visible.size(1)):
            view = (slice(b, b + 1), slice(n, n + 1))
            camera_outputs.append(attention(
                query[b:b + 1], tuple(image[view] for image in images),
                uv[view], visible[view], extent[view], bias[b:b + 1] if with_bias else None,
            ))
        counts = visible[b].any(-1).sum(0).clamp_min(1).unsqueeze(-1)
        expected.append(torch.stack(camera_outputs).sum(0) / counts)
    expected = torch.cat(expected)
    torch.testing.assert_close(actual, expected)
    assert actual[2].count_nonzero() == 0
    inputs = [query, *images, uv, *attention.parameters()]
    if bias is not None:
        inputs.append(bias)
    upstream = torch.randn(actual.shape, generator=rng)
    gradients = torch.autograd.grad(actual, inputs, upstream)
    reference_gradients = torch.autograd.grad(expected, inputs, upstream)
    for grad, ref in zip(gradients, reference_gradients, strict=True):
        torch.testing.assert_close(grad, ref, rtol=1e-5, atol=1e-6)


def test_resnet50_feeds_the_neck_at_odd_image_sizes(cfg):
    model = build_small_model(cfg, 12, 8)
    features = model.img_backbone(torch.randn(2, 3, 65, 95))
    assert [tuple(feature.shape) for feature in features] == [(2, 512, 9, 12), (2, 1024, 5, 6), (2, 2048, 3, 3)]
    fused = model.img_neck(features)[0]
    assert fused.shape == (2, 256, 9, 12)
    fused.square().mean().backward()
    assert all(p.grad is not None for p in model.img_backbone.parameters() if p.requires_grad)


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
    assert losses["loss_perspective_cls"] > 0
    assert bool(losses["loss_perspective_bbox"] > 0) == with_positive
    assert bool(losses["loss_perspective_centerness"] > 0) == with_positive
    sum(v for k, v in losses.items() if "loss" in k).backward()
    for module in (
        model.fusion_layer.residual,
        model.bbox_head.heatmap_head,
        model.map_head.seg,
        model.occ_head.predictor,
    ):
        assert any(
            p.grad is not None and p.grad.isfinite().all() and p.grad.abs().max() > 0
            for p in module.parameters()
        )


@pytest.mark.parametrize("depth_supervision", [False, True])
def test_detection_loss_backward_and_prediction(cfg, depth_supervision, monkeypatch):
    cfg = deepcopy(cfg)
    cfg.model.occ_head = None
    if depth_supervision:
        cfg.model.sparse_depth_head = dict(type="SparseCameraDepthHead", in_channels=cfg.model.img_neck.out_channels)
    model = build_small_model(cfg, 12, 8)
    model.view_transform.layers.append(deepcopy(model.view_transform.layers[0]))
    assert model.fusion_layer[0].weight.shape == (256, 640, 3, 3)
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
        points[:, 4] = 0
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
    projection_batches = []
    attention_batches = []
    solve = torch.linalg.solve
    prepare_inputs = view_transform.SpatialCrossAttention.prepare_inputs

    def count_projection(matrix, rhs, **options):
        if matrix.ndim == 4 and rhs.shape[-2:] == (3, 4):
            projection_batches.append(rhs.shape[0])
        return solve(matrix, rhs, **options)

    def count_preparation(attention, images, uv, visible, extent):
        attention_batches.append(len(uv))
        return prepare_inputs(attention, images, uv, visible, extent)

    monkeypatch.setattr(torch.linalg, "solve", count_projection)
    monkeypatch.setattr(view_transform.SpatialCrossAttention, "prepare_inputs", count_preparation)
    losses = model(**batch, mode="loss")
    assert projection_batches == attention_batches == [2]
    assert ("loss_lidar_depth" in losses) is depth_supervision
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
        model.lidar_backbone,
        model.lidar_neck,
        model.fusion_layer[-2],
        model.fusion_layer.residual,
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
    if depth_supervision:
        assert model.sparse_depth_head.predictor[-1].bias.grad.abs().max() > 0
        model.sparse_depth_head.register_forward_hook(lambda *_: pytest.fail("Depth head ran during inference"))
    with torch.no_grad():
        outputs = model(**batch, mode="tensor")
        tensor = outputs["detection"]
        assert outputs["map"]["points"].shape == (2, 2, 4, 4, 2)
        assert tensor[0][0]["dense_heatmap"].shape == (2, 10, 12, 8)
        instances = [s.gt_instances_3d for s in batch["data_samples"]]
        heatmap = model.bbox_head.get_targets(instances, tensor[0])[-1]
        assert heatmap[:, 0, 10, 2].eq(1).all()
        preds = model.test_step(raw)
        assert projection_batches == attention_batches == [2, 2, 2]
        assert len(preds) == 2
        assert all(p.pred_map_vectors.points.shape == (4, 4, 2) for p in preds)
        assert all(
            torch.isfinite(p.pred_instances_3d.bboxes_3d.tensor).all() for p in preds
        )


def test_shared_bev_residual_preserves_pretrained_fusion_at_initialization():
    cfg = Config.fromfile(SINGLE_SCALE_CONFIG)
    fusion = MODELS.build(cfg.model.fusion_layer).eval()
    assert isinstance(fusion[-2], SqueezeExcitation)
    assert fusion[-1] is fusion.residual
    assert sum(p.numel() for p in fusion.residual.parameters()) == 69_888

    cfg.merge_from_dict({"model.fusion_layer.residual_channels": None})
    original = MODELS.build(cfg.model.fusion_layer).eval()
    missing, unexpected = fusion.load_state_dict(original.state_dict(), strict=False)
    assert not unexpected and missing and all(key.startswith("residual.") for key in missing)
    inputs = [torch.randn(1, c, 7, 5) for c in fusion.in_channels]
    with torch.no_grad():
        torch.testing.assert_close(fusion(inputs), original(inputs), rtol=0, atol=0)


def test_single_scale_heads_share_one_bev(tmp_path):
    cfg = Config.fromfile(SINGLE_SCALE_CONFIG)
    cfg.model.occ_head.roi_xy = (0.6, 1.2, 3.6, 3.6)
    saved = tmp_path / "single_scale.py"
    cfg.dump(saved)
    model = build_small_model(Config.fromfile(saved), 12, 8).eval()
    assert len(model.lidar_backbone.blocks) == len(model.lidar_neck.deblocks) == 3
    assert model.fusion_layer.out_channels == 256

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
    root = getenv("NUSCENES_DEMO_ROOT")
    if not root:
        pytest.skip("Set NUSCENES_DEMO_ROOT to the MMDetection3D nuScenes demo data directory")
    demo = Path(root)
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
    steps = [step.type for step in cfg.train_pipeline]
    start, stop = steps.index(ToKeyEgo), steps.index(FilterLidarRange)
    data = Compose(cfg.train_pipeline[:start])(train_dataset.get_data_info(0))
    raw_centres = data["gt_bboxes_3d"].gravity_center.clone()
    data = Compose(cfg.train_pipeline[start:stop])(data)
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
    assert fusion_shapes == [(1, 256, 184, 100), (1, 384, 184, 100)]
    assert torch.isfinite(result[0].pred_instances_3d.bboxes_3d.tensor).all()
    assert result[0].pred_map_vectors.points.shape == (50, 20, 2)
    assert torch.isfinite(result[0].pred_map_vectors.points).all()
    assert result[0].pred_occ_semantics.shape == (400, 200, 16)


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
def test_model_optional_heads_without_inactive_labels(occ_cfg, enabled, monkeypatch):
    config = occ_cfg
    config.model.perspective_head = None  # This test substitutes a precomputed BEV.
    for name in ("bbox_head", "map_head", "occ_head"):
        if name not in enabled:
            config.model.pop(name)
    model = build_small_model(config, 12, 8).eval()
    feature = torch.randn(1, model.fusion_layer.out_channels, 12, 8, requires_grad=True)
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

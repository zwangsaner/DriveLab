# Copyright (c) OpenMMLab. All rights reserved.
from copy import deepcopy

import numpy as np
import pytest
import torch
from PIL import Image

from mmdet3d.models import draw_heatmap_gaussian
from mmdet3d.structures import LiDARInstance3DBoxes, LiDARPoints
from mmengine.dataset import Compose
from mmengine.registry import MODELS, TASK_UTILS, TRANSFORMS
from mmengine.structures import InstanceData
from projects.bevformer_pillars.datasets.transforms import (
    BEVFusionGlobalRotScaleTrans,
    CropMultiViewImages,
    FormatMultiViewImages,
    LoadAlignedLidarSweeps,
    LoadCroppedMultiViewImages,
    LoadFullFrameMultiViewImages,
    LoadMultiViewImages,
    MultiViewColorJitter,
    RandomImageFlip,
    RandomLateralFlip,
    RandomPointThinning,
    ResizeCropMultiViewImages,
    ResizeMultiViewImages,
)
from projects.bevformer_pillars.models.encoders.view_transform import (
    project_reference_points,
)
from projects.bevformer_pillars.models.heads.detection_head import AlignedTransFusionBBoxCoder
from projects.bevformer_pillars.models.heads.transfusion_boxes import TransFusionBBoxCoder
from projects.bevformer_pillars.tests.helpers import (
    build_small_model,
    image_meta,
)


def _sweep_loader(pipeline):
    return next(step for step in pipeline if step.type is LoadAlignedLidarSweeps)


def test_multisweep_pose_and_evaluation_selection(cfg, tmp_path):
    pillars = MODELS.build(cfg.model.pillar_layer)
    key = torch.tensor([[0.33, 15.33, -1.0, 0.0, 0.0]])
    sensor_to_ego = np.array(
        [[0, -1, 0, 1], [1, 0, 0, 0], [0, 0, 1, 1.7], [0, 0, 0, 1.0]]
    )
    ego_to_world = np.eye(4)
    ego_to_world[:3, 3] = [100, -40, 2]
    root_info = dict(
        timestamp=100.0,
        ego2global=ego_to_world,
        lidar_points=dict(lidar2ego=sensor_to_ego),
    )
    sweeps = []
    for i in range(1, 11):
        angle = np.deg2rad(10 + i)
        c, s = np.cos(angle), np.sin(angle)
        pose = np.array([[c, -s, 0, 2], [s, c, 0, -1], [0, 0, 1, 0.25], [0, 0, 0, 1.0]])
        sweep_xyz = pose[:3, :3] @ key[0, :3].numpy() + pose[:3, 3]
        path = tmp_path / f"sweep{i}.bin"
        np.array([[*sweep_xyz, i, 0]], dtype=np.float32).tofile(path)
        lidar = dict(lidar_path=str(path), lidar2ego=sensor_to_ego)
        if i % 2:
            lidar["lidar2sensor"] = pose
        sweep_ego_to_world = (
            ego_to_world
            @ sensor_to_ego
            @ np.linalg.inv(pose)
            @ np.linalg.inv(sensor_to_ego)
        )
        sweeps.append(
            dict(
                timestamp=100.0 - i / 10,
                lidar_points=lidar,
                ego2global=sweep_ego_to_world,
            )
        )

    for test_mode, pipeline in ((False, cfg.train_pipeline), (True, cfg.test_pipeline)):
        loader = Compose([_sweep_loader(pipeline)])
        assert loader.transforms[0].test_mode == test_mode
        sample = dict(
            root_info,
            points=LiDARPoints(key.clone(), points_dim=5),
            lidar_sweeps=sweeps[::-1],
        )
        points = loader(sample)["points"].tensor
        assert len(points) == 10 and len(points[1:, 3].unique()) == 9
        torch.testing.assert_close(
            points[:, :3], key[:, :3].expand(10, -1), atol=3e-6, rtol=0
        )
        torch.testing.assert_close(points[:, 4], points[:, 3] / 10)
        _, _, coords = pillars(list(points.split(1)))
        assert (coords[:, [3, 2]] // 2).tolist() == [[50, 75]] * 10
        if test_mode:
            assert points[1:, 3].tolist() == list(range(1, 10))


@pytest.mark.parametrize("pad", [False, True])
def test_empty_history_has_one_padding_policy(cfg, pad):
    loader = Compose([dict(_sweep_loader(cfg.test_pipeline), pad_empty_sweeps=pad, sweeps_num=2)])
    raw = torch.tensor([[0.4, 0.5, -1, 3, 7], [2.0, 0.5, -1, 8, 7]])
    for metadata in ({}, {"lidar_sweeps": []}):
        sample = dict(
            metadata, timestamp=1.0, points=LiDARPoints(raw.clone(), points_dim=5)
        )
        out = loader(sample)["points"].tensor
        assert out[:, 3].tolist() == ([3, 8, 8, 8] if pad else [3, 8])
        assert out[:, 4].eq(0).all()


def test_multisweep_points_on_bev_cell_edges(cfg, tmp_path):
    key = torch.tensor(
        [[0.33, y, -1, 1, 0] for y in (14.999, 15.0, 15.001, 15.33)]
        + [[0.123, 0.0, -1, 1, 0]]
    )
    c, s = np.cos(np.deg2rad(10)), np.sin(np.deg2rad(10))
    pose = np.array([[c, -s, 0, 2], [s, c, 0, -1], [0, 0, 1, 0.25], [0, 0, 0, 1]])
    raw = key.numpy().copy()
    raw[:, :3] = key[:, :3].numpy() @ pose[:3, :3].T + pose[:3, 3]
    path = tmp_path / "edge_points.bin"
    raw.tofile(path)
    lidar = dict(lidar_path=str(path), lidar2sensor=pose)
    merged = Compose([_sweep_loader(cfg.test_pipeline)])(
        dict(
            timestamp=1.0,
            points=LiDARPoints(key.clone(), points_dim=5),
            lidar_sweeps=[dict(timestamp=0.9, lidar_points=lidar)],
        )
    )["points"].tensor

    encoded = np.column_stack([raw[:, :3], np.ones(len(raw))])
    reference = np.linalg.solve(pose, encoded.T).T[:, :3]
    np.testing.assert_allclose(merged[len(key) :, :3], reference, rtol=0, atol=1e-6)
    # The last keyframe return is on y=0. Its independently encoded sweep
    # return decodes just below zero, even with a float64 inverse.
    assert -1e-7 < reference[-1, 1] < 0
    pillars = MODELS.build(cfg.model.pillar_layer)
    _, _, coords = pillars(list(merged.split(1)))
    cells = (coords[:, [3, 2]] // 2).reshape(2, len(key), 2)
    common = [[50, 74], [50, 75], [50, 75], [50, 75]]
    assert cells.tolist() == [common + [[50, 50]], common + [[50, 49]]]


@torch.no_grad()
@pytest.mark.parametrize(
    "device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
)
def test_detection_heatmap_and_pillars_share_cell_edges(cfg, device):
    below_15 = np.nextafter(np.float32(15), np.float32(0)).item()
    # Represented metric x, y, class, expected ix, iy.
    cases = [
        (0.33, 0.0, 0, 50, 50),
        (0.33, -1e-7, 1, 50, 49),
        (0.33, 1e-7, 2, 50, 50),
        (0.33, 14.999, 0, 50, 74),
        (0.33, 15.0, 3, 50, 75),
        (0.33, 15.001, 4, 50, 75),
        (0.0, 15.0, 5, 50, 75),
        (-2.4, 3.0, 6, 45, 55),
        (0.33, 0.61, 0, 50, 51),
        (-1e-15, 15.33, 7, 49, 75),
        (0.33, below_15, 8, 50, 74),
        (-29.9, -29.9, 2, 0, 0),
        (79.9, 29.9, 2, 183, 99),
    ]
    xy = torch.tensor([row[:2] for row in cases], device=device)
    labels = torch.tensor([row[2] for row in cases], device=device)
    boxes = xy.new_tensor([-1, 1, 1, 1, 0, 0, 0]).repeat(len(xy), 1)
    boxes[8, 1:3] = xy.new_tensor([4.8, 7.2])  # Overlaps the first class-0 box.
    gt = InstanceData(
        bboxes_3d=LiDARInstance3DBoxes(torch.cat([xy, boxes], dim=1), box_dim=9),
        labels_3d=labels,
    )
    head = MODELS.build(dict(cfg.model.bbox_head, num_proposals=len(cases)))
    head = head.to(device).eval()
    feats = [xy.new_zeros((1, cfg.model.bbox_head.in_channels, *cfg.bev_shape))]
    heatmap = head.get_targets([gt], head(feats, [{}])[0])[-1][0]
    pillars = MODELS.build(cfg.model.pillar_layer)
    points = torch.cat([xy, xy.new_zeros((len(xy), 3))], dim=1)
    _, _, coords = pillars(list(points.split(1)))
    cells = (coords[:, [3, 2]] // 2).tolist()
    assert cells == [list(row[3:]) for row in cases]
    expected = torch.zeros_like(heatmap)
    radii = [head.train_cfg.min_radius] * len(cases)
    radii[8] = 4
    for (ix, iy), label, radius in zip(cells, labels, radii):
        draw_heatmap_gaussian(expected[label], (iy, ix), radius)
    torch.testing.assert_close(heatmap, expected, rtol=0, atol=0)


@pytest.mark.parametrize("flip", [False, True])
def test_fixed_crop_pixels_and_camera_visibility(cfg, tmp_path, monkeypatch, flip):
    sizes = {"front": (1600, 900), "side": (960, 720)}
    images, expected_images = {}, []
    for name, (w, h) in sizes.items():
        y, x = np.ogrid[:h, :w]
        pixels = ((x + 3 * y) % 251).astype(np.uint8)
        src = Image.fromarray(pixels).convert("RGB")
        path = tmp_path / f"{name}.png"
        src.save(path)
        images[name] = dict(img_path=str(path), cam2img=np.eye(3), lidar2cam=np.eye(4))
        resized = np.asarray(src.resize((800, 450), Image.Resampling.BILINEAR))
        crop = resized[2:450, 16:784]
        expected_images.append(crop[:, ::-1] if flip else crop)

    resize_calls = []
    resize = Image.Image.resize

    def record_resize(image, size, resample=None, box=None):
        resize_calls.append((size, box))
        return resize(image, size, resample, box)

    monkeypatch.setattr(Image.Image, "resize", record_resize)
    load, resize_step, crop, format_images = cfg.test_pipeline[:4]
    load = dict(load, cameras=tuple(sizes))
    mirror = dict(type=RandomImageFlip, prob=float(flip))
    data = Compose([load, resize_step, crop, mirror, format_images])(dict(images=images))
    assert resize_calls == [((800, 450), None)] * 2
    resize_calls.clear()
    fixed = dict(type=ResizeCropMultiViewImages, resize_size=(800, 450), crop_size=(768, 448), keep_bottom=True)
    direct = Compose([load, fixed, mirror, format_images])(dict(images=images))
    assert resize_calls == [((768, 448), (32, 4, 1568, 900)), ((800, 450), None)]
    np.testing.assert_array_equal(direct["img"], data["img"])
    np.testing.assert_allclose(direct["img_aug_matrix"], data["img_aug_matrix"])
    assert data["img_shape"] == (448, 768)
    np.testing.assert_array_equal(data["view_shapes"], [(448, 768)] * 2)
    for actual, expected in zip(data["img"], expected_images):
        np.testing.assert_array_equal(actual, expected)

    # For the front view these points straddle each edge of the crop.
    xy = np.array(
        [
            [30, 450],
            [32, 450],
            [1567, 450],
            [1568, 450],
            [800, 3],
            [800, 4],
            [800, 899],
            [800, 900],
        ]
    )
    refs = torch.tensor(np.c_[xy, np.ones((len(xy), 2))], dtype=torch.float32)
    uv, visible, extent = project_reference_points(refs[:, None], [data], (448, 768))
    torch.testing.assert_close(extent, torch.ones_like(extent))
    assert visible[0, 0, :, 0].tolist() == [False, True, True, False] * 2
    for n, (w, h) in enumerate(sizes.values()):
        edges = (xy + 0.5) * [800 / w, 450 / h] - [16, 2]
        if flip:
            edges[:, 0] = 768 - edges[:, 0]
        keep = ((edges >= 0) & (edges < [768, 448])).all(axis=1)
        np.testing.assert_array_equal(visible[0, n, :, 0], keep)
        np.testing.assert_allclose(
            uv[0, n, keep, 0].numpy() * [768, 448], edges[keep], atol=1e-4, rtol=0
        )


def test_flip_then_crop_then_resize_composes_per_view_geometry(tmp_path, monkeypatch):
    images, sources = {}, []
    for name, w, h in (("front", 11, 7), ("left", 8, 5)):
        pixels = np.arange(h * w * 3, dtype=np.uint8).reshape(h, w, 3)
        path = tmp_path / f"{name}.png"
        Image.fromarray(pixels).save(path)
        images[name] = dict(img_path=str(path), cam2img=np.eye(3), lidar2cam=np.eye(4))
        sources.append(pixels)

    draws = iter((0.2, 0.8))
    monkeypatch.setattr(np.random, "rand", lambda: next(draws))
    pipeline = Compose(
        [
            LoadMultiViewImages(("front", "left")),
            RandomImageFlip(prob=0.5),
            CropMultiViewImages(size=(6, 4), keep_bottom=True),
            ResizeMultiViewImages(size=(9, 8)),
            FormatMultiViewImages(),
        ]
    )
    data = pipeline(dict(images=images))
    assert data["img_shape"] == (8, 9)
    np.testing.assert_array_equal(data["view_shapes"], [(8, 9)] * 2)
    np.testing.assert_array_equal(data["lidar2img"], [np.eye(4)[:3]] * 2)
    for i, pixels in enumerate((sources[0][:, ::-1], sources[1])):
        left = (pixels.shape[1] - 6) // 2
        crop = pixels[-4:, left : left + 6]
        expected = Image.fromarray(crop).resize((9, 8), Image.Resampling.BILINEAR)
        np.testing.assert_array_equal(data["img"][i], expected)
    # Original pixel centres at the top left of each selected region.
    corners = np.array([[8, 3, 0, 1], [1, 1, 0, 1]])
    projected = (data["img_aug_matrix"] @ corners[..., None])[..., 0]
    np.testing.assert_allclose(projected, [[0.25, 0.5, 0, 1]] * 2)
    np.testing.assert_allclose(data["img_aug_matrix"][:, 0, 0], [-1.5, 1.5])


def test_loading_without_geometry_pads_after_shared_jitter(tmp_path, monkeypatch):
    images = {}
    for name, size in (("front", (7, 6)), ("side", (4, 3))):
        path = tmp_path / f"{name}.png"
        Image.new("RGB", size, (100, 100, 100)).save(path)
        images[name] = dict(img_path=str(path), cam2img=np.eye(3), lidar2cam=np.eye(4))

    factors = iter((1.2, 0.7, 1.0))
    monkeypatch.setattr(np.random, "uniform", lambda lo, hi: next(factors))
    pipeline = Compose(
        [
            LoadMultiViewImages(("side", "front")),
            MultiViewColorJitter(brightness=0.2, contrast=0.3),
            FormatMultiViewImages(),
        ]
    )
    data = pipeline(dict(images=images))
    np.testing.assert_array_equal(data["img_aug_matrix"], [np.eye(4)] * 2)
    np.testing.assert_array_equal(data["view_shapes"], [(3, 4), (6, 7)])
    side, front = data["img"]
    np.testing.assert_array_equal(side[:3, :4], front[:3, :4])
    assert front.min() == front.max() == 120
    assert not side[3:].any() and not side[:, 4:].any()


def test_saved_crop_config_without_keep_bottom_uses_center():
    loader_cfg = dict(
        type="projects.bevformer_pillars.datasets.transforms.LoadCroppedMultiViewImages",
        cameras=("front",),
        resize_size=(800, 450),
        crop_size=(768, 448),
    )
    assert TRANSFORMS.build(loader_cfg).crop_box == (16, 1, 784, 449)


@pytest.mark.parametrize("flip", [False, True])
def test_smaller_camera_output_keeps_crop_and_normalized_projection(tmp_path, flip):
    path = tmp_path / "front.png"
    source = Image.fromarray(np.tile(np.arange(1600, dtype=np.uint8), (900, 1))).convert("RGB")
    source.save(path)
    images = {"front": dict(img_path=str(path), cam2img=np.eye(3), lidar2cam=np.eye(4))}
    loader = dict(
        type=LoadCroppedMultiViewImages,
        cameras=("front",),
        resize_size=(800, 450),
        crop_size=(768, 448),
        keep_bottom=True,
        flip_prob=float(flip),
    )
    full = TRANSFORMS.build(loader)(dict(images=images))
    small = TRANSFORMS.build(dict(loader, output_size=(576, 336)))(dict(images=images))
    assert small["img_shape"] == (336, 576)
    expected = np.asarray(source.resize((576, 336), Image.Resampling.BILINEAR, box=(32, 4, 1568, 900)))
    np.testing.assert_array_equal(small["img"][0], expected[:, ::-1] if flip else expected)

    xy = torch.tensor([[30, 450], [32, 4], [600, 450], [1567, 899], [1568, 450], [800, 900]])
    refs = torch.cat((xy, torch.ones((len(xy), 2))), dim=-1).float()[:, None]
    full_uv, full_visible, _ = project_reference_points(refs, [full], full["img_shape"])
    small_uv, small_visible, _ = project_reference_points(refs, [small], small["img_shape"])
    torch.testing.assert_close(small_visible, full_visible)
    torch.testing.assert_close(small_uv, full_uv, atol=1e-6, rtol=0)


def test_fixed_crop_rejects_implicit_pillow_padding():
    with pytest.raises(ValueError, match="fit inside"):
        ResizeCropMultiViewImages(resize_size=(800, 450), crop_size=(801, 448))


@pytest.mark.parametrize("image_flip", [False, True])
@pytest.mark.parametrize("lidar_aug", [False, True])
def test_projection_after_real_transforms(tmp_path, image_flip, lidar_aug):
    # Views arrive out of order, with different sizes and intrinsics.
    infos = {}
    for i, (name, width, height) in enumerate([("right", 83, 51), ("left", 65, 45)]):
        pixels = np.zeros((height, width, 3), np.uint8)
        pixels[:7, :7, 0], pixels[-7:, -7:, 1] = 255, 255
        path = tmp_path / f"{name}.png"
        Image.fromarray(pixels).save(path)
        k = np.array([[26, 0, 30 + i], [0, 23, 18 + i], [0, 0, 1.0]])
        infos[name] = dict(img_path=str(path), cam2img=k, lidar2cam=np.eye(4))

    names = ["left", "right"]
    raw = torch.tensor([[1.2, -0.7, 4.0], [-1.1, 0.4, 5.0], [0.0, 0.0, -1.0]])
    loader = LoadFullFrameMultiViewImages(
        cameras=names, scale=0.6, flip_prob=float(image_flip)
    )
    data = loader(dict(images=infos, points=LiDARPoints(raw.clone(), points_dim=3)))
    if lidar_aug:
        global_aug = BEVFusionGlobalRotScaleTrans(
            rot_range=[0.31, 0.31], scale_ratio_range=[1.09, 1.09], translation_std=0.2
        )
        data = global_aug(data)
        data = RandomLateralFlip(prob=1.0)(data)

    augmented = data["points"].tensor
    refs = torch.cat((augmented, torch.ones(3, 1)), -1)[:, None, :]
    uv, visible, _ = project_reference_points(refs, [data], (32, 64))
    assert visible[0, :, :, 0].tolist() == [[True, True, False]] * 2
    for n, name in enumerate(names):
        h, w = data["view_shapes"][n]
        with Image.open(infos[name]["img_path"]) as original_image:
            width, height = original_image.size
        # Independent expected result from the original, unaugmented points.
        original = raw[:2].numpy() @ infos[name]["cam2img"].T
        edges = (original[:, :2] / original[:, 2:] + 0.5) * [w / width, h / height]
        if image_flip:
            edges[:, 0] = w - edges[:, 0]
        actual = uv[0, n, :2, 0].numpy() * [64, 32]
        np.testing.assert_allclose(actual, edges, rtol=0.0, atol=1e-4)
        img = data["img"][n]
        assert img[0, w - 1 if image_flip else 0, 0] == 255
        assert img[h - 1, 0 if image_flip else w - 1, 1] == 255
        assert not img[h:].any() and not img[:, w:].any()


@pytest.mark.parametrize(
    "stride,kernel_size",
    [(None, 2), (1, 1), (2.4, 1)],
    ids=["default_2x2", "one_to_one", "area_2.4"],
)
def test_rectangular_camera_and_pillar_cells_align(cfg, stride, kernel_size):
    nx, ny = 14, 10
    model = build_small_model(cfg, nx, ny, pillar_stride=stride).eval()
    projection = model.pillar_downsample[0]
    assert projection.kernel_size == projection.stride == (kernel_size,) * 2
    assert projection.padding == (0, 0)
    ix, iy = 9, 2
    # Map each metric BEV centre to the centre of one image feature pixel.
    scale = 1 / cfg.bev_resolution
    proj = np.array([[scale, 0, 0, -0.5], [0, scale, 0, -0.5], [0, 0, 0, 1.0]])
    meta = image_meta([proj, proj], ny, nx)
    view = model.view_transform
    with torch.no_grad():
        attn = view.layers[0].cross_attn
        attn.offsets.weight.zero_()
        attn.offsets.bias.zero_()
        blank = torch.zeros(1, 2, 256, ny, nx)
        marked = blank.clone()
        marked[:, 0, 0, iy, ix] = 10
        delta = view(marked, [meta], (ny, nx)) - view(blank, [meta], (ny, nx))
        assert (delta[0].abs().amax(0) > 1e-5).nonzero().tolist() == [[ix, iy]]

        first, second = model.pts_voxel_encoder.vfe_layers
        first.linear.weight.zero_()
        first.linear.weight[0, 3] = 1  # encode only the intensity marker
        second.linear.weight.zero_()
        second.linear.weight[0, 64] = 1  # read the pillar's pooled intensity
        projection.weight.fill_(1)
        dx_pillar, dy_pillar = model.pillar_layer.pillar_size
        # Use all pillars lying wholly inside this camera query footprint.
        ratio = cfg.bev_resolution / np.array([dx_pillar, dy_pillar])
        cell = np.array([ix, iy])
        start = np.ceil(np.round(cell * ratio, 10)).astype(int)
        stop = np.floor(np.round((cell + 1) * ratio, 10)).astype(int)
        cells = [
            (x, y) for y in range(start[1], stop[1]) for x in range(start[0], stop[0])
        ]
        points = torch.tensor(
            [
                [(x + 0.5) * dx_pillar, (y + 0.5) * dy_pillar, 0.0, 1.0, 0.0]
                for x, y in cells
            ]
        )
        adjacent = points[:1].clone()
        adjacent[:, 0] += cfg.bev_resolution
        scenes = [points, *points.split(1), adjacent, points[:0]]
        features, counts, coords = model.pillar_layer(scenes)
        assert sorted(coords[coords[:, 0] == 0].tolist()) == [
            [0, 0, y, x] for x, y in cells
        ]
        projected = []
        hook = model.pillar_downsample.register_forward_hook(lambda _, args, output: projected.append(output))
        lidar = model.extract_pts_feat(scenes, batch_size=len(scenes))
        hook.remove()
        assert lidar.shape == (len(scenes), 384, nx, ny)
        old = dict(voxels=features, num_points=counts, coors=coords)
        torch.testing.assert_close(model.extract_pts_feat(old, len(scenes)), lidar)
        old["coors"] = coords.clone()
        old["coors"][0, 1] = 1
        with pytest.raises(ValueError, match="z=0"):
            model.extract_pts_feat(old, len(scenes))
        aligned = projected[0].transpose(2, 3)
        for bev in aligned[:-2]:
            assert bev.abs().amax(0).nonzero().tolist() == [[ix, iy]]
        torch.testing.assert_close(aligned[0], aligned[1:-2].sum(0))
        assert aligned[-2].abs().amax(0).nonzero().tolist() == [[ix + 1, iy]]
        assert aligned[-1].count_nonzero() == 0


def test_camera_visibility_is_per_sample_and_excludes_padding(cfg):
    model = build_small_model(cfg, 12, 8).view_transform.eval()
    proj = np.array([[4, 0, 0, 0], [0, 3, 0, 0], [0, 0, 0, 1.0]])
    a = image_meta([proj, proj], 16, 32)
    b = image_meta([proj, proj], 10, 12)
    b["img_aug_matrix"][0, 0, 0] = -1
    b["img_aug_matrix"][0, 0, 3] = 11
    b["lidar_aug_matrix"][1, 3] = 1.5
    uv, vis, _ = project_reference_points(model.reference_points, [a, b], (16, 32))
    assert not torch.equal(vis[0], vis[1])
    assert (uv[1][vis[1]] < torch.tensor([12 / 32, 10 / 16])).all()
    features = torch.randn(2, 2, 256, 8, 16)
    with torch.no_grad():
        encoder_outputs = []
        hook = model.layers[-1].register_forward_hook(
            lambda _, args, tokens: encoder_outputs.append(tokens)
        )
        batch = model(features, [a, b], (16, 32))
        hook.remove()
        expected = encoder_outputs[0].reshape(2, 8, 12, 256).permute(0, 3, 2, 1)
        torch.testing.assert_close(batch, expected, rtol=0, atol=0)
        singles = torch.cat(
            [model(f[None], [m], (16, 32)) for f, m in zip(features, [a, b])]
        )
        torch.testing.assert_close(batch, singles, atol=1e-5, rtol=1e-5)
        features[1, :, :, 5:, :] = 1e4
        features[1, :, :, :, 6:] = 1e4
        torch.testing.assert_close(model(features, [a, b], (16, 32)), batch)
        b["lidar2img"][:, 2, 3] = -1  # all anchors behind both cameras
        hidden = model(features[1:], [b], (16, 32))
        assert torch.isfinite(hidden).all()
        torch.testing.assert_close(hidden, model(-features[1:], [b], (16, 32)))


def test_asymmetric_grid_and_box_decoding(cfg):
    assert (
        cfg.point_cloud_range
        == cfg.model.pillar_layer.valid_range
        == [-30, -30, -1, 80, 30, 5.4]
    )
    assert cfg.bev_grid_range == cfg.pillar_grid_range == [-30, -30, -1, 80.4, 30, 5.4]
    assert cfg.grid_size == [368, 200, 1] and cfg.bev_shape == [184, 100]
    assert cfg.model.bbox_head.train_cfg.grid_size == [100, 184, 1]
    assert cfg.model.bbox_head.test_cfg.grid_size == [184, 100, 1]
    layer = MODELS.build(cfg.model.pillar_layer)
    xy = torch.tensor(
        [
            [79.99, 0.0],
            [-29.99, 29.99],
            [80.1, 0.0],
            [-30.1, 0.0],
            [0.0, -30.1],
            [0.0, 30.1],
        ]
    )
    _, counts, coords = layer([torch.cat([xy, torch.zeros(6, 3)], dim=1)])
    assert counts.tolist() == [1, 1]
    assert coords.tolist() == [[0, 0, 100, 366], [0, 0, 199, 0]]
    coder = TASK_UTILS.build(cfg.model.bbox_head.bbox_coder)
    boxes = coder.decode(
        torch.ones(1, 10, 6),
        torch.ones(1, 2, 6),
        torch.zeros(1, 3, 6),
        ((xy + 30.0) / 0.6).T[None],
        torch.zeros(1, 1, 6),
        None,
        filter=True,
    )
    torch.testing.assert_close(boxes[0]["bboxes"][:, :2], xy[:2])


@pytest.mark.parametrize("coder_type", [TransFusionBBoxCoder, AlignedTransFusionBBoxCoder])
def test_box_decoder_applies_explicit_zero_threshold(coder_type):
    coder = coder_type([0, 0], 1, [1, 1], post_center_range=[-1, -1, -1, 3, 3, 3], score_threshold=0.0)

    def decode():
        return coder.decode(
            torch.tensor([[[0.0, 0.5]]]), torch.ones(1, 2, 2), torch.zeros(1, 3, 2),
            torch.zeros(1, 2, 2), torch.zeros(1, 1, 2), None, filter=True,
        )[0]["scores"]

    torch.testing.assert_close(decode(), torch.tensor([0.5]))
    coder.score_threshold = None
    torch.testing.assert_close(decode(), torch.tensor([0.0, 0.5]))


def test_box_decoder_can_reuse_head_outputs():
    coder = TransFusionBBoxCoder([5, -2], 2, [0.5, 0.25])
    center = torch.ones(1, 2, 2)
    dim = torch.zeros(1, 3, 2)
    args = torch.ones(1, 1, 2), torch.ones(1, 2, 2), dim, center, torch.zeros(1, 1, 2), None
    first = coder.decode(*args)[0]["bboxes"]
    torch.testing.assert_close(first, coder.decode(*args)[0]["bboxes"])
    assert center.eq(1).all() and dim.eq(0).all()


def test_transfusion_unit_nms_kernel_keeps_all_local_scores(cfg):
    head = build_small_model(cfg, 12, 8).bbox_head.eval()
    head.nms_kernel_size = 1
    with torch.no_grad():
        outputs = head(torch.rand(1, head.in_channels, 12, 8), [{}])[0][0]
    expected = outputs["dense_heatmap"].sigmoid().flatten(1).topk(head.num_proposals).values
    scores = outputs["query_heatmap_score"].gather(1, head.query_labels[:, None]).squeeze(1)
    torch.testing.assert_close(scores, expected)


@pytest.mark.parametrize("prob,sign", [(0.0, 1.0), (1.0, -1.0)])
def test_lateral_flip_preserves_front_and_composes_pose(prob, sign):
    prior = np.eye(4, dtype=np.float32)
    prior[:2, 3] = [2.0, 3.0]
    point = [4.0, 75.0, 0.0]
    sample = dict(
        points=LiDARPoints([point], points_dim=3),
        gt_bboxes_3d=LiDARInstance3DBoxes(
            [[*point, 2.0, 4.0, 1.0, 0.2, 1.0, -3.0]], box_dim=9
        ),
        lidar_aug_matrix=prior.copy(),
    )
    transformed = RandomLateralFlip(prob)(sample)
    expected = [sign * 4.0, 75.0, 0.0]
    np.testing.assert_allclose(transformed["points"].tensor[0], expected)
    box = transformed["gt_bboxes_3d"].tensor[0]
    np.testing.assert_allclose(box[:3], expected)
    np.testing.assert_allclose(box[7:], [sign, -3.0])
    np.testing.assert_allclose(
        transformed["lidar_aug_matrix"], np.diag([sign, 1.0, 1.0, 1.0]) @ prior
    )


def test_full_frame_jitter_and_point_thinning_keep_coordinates(tmp_path, monkeypatch):
    path = tmp_path / "view.png"
    Image.fromarray(np.full((8, 12, 3), 100, np.uint8)).save(path)
    info = dict(img_path=str(path), cam2img=np.eye(3), lidar2cam=np.eye(4))
    sample = dict(images={"a": info, "b": info})
    monkeypatch.setattr(np.random, "uniform", lambda lo, hi: hi)
    loader = LoadFullFrameMultiViewImages(
        ("a", "b"), scale_range=(0.5, 0.75), color_jitter=(0.2, 0, 0)
    )
    augmented = loader(deepcopy(sample))
    assert all(im.shape == (6, 9, 3) for im in augmented["img"])
    assert np.array_equal(augmented["img"][0], augmented["img"][1])
    assert abs(int(augmented["img"][0][0, 0, 0]) - 120) <= 1
    geom = LoadFullFrameMultiViewImages(("a", "b"), scale=0.75)(sample)
    np.testing.assert_array_equal(augmented["img_aug_matrix"], geom["img_aug_matrix"])
    points = LiDARPoints(torch.arange(20.0).reshape(4, 5), points_dim=5)
    monkeypatch.setattr(np.random, "random", lambda n: np.array([0.1, 0.9, 0.2, 0.8]))
    out = RandomPointThinning(0.3)(
        dict(
            points=points,
            lidar_aug_matrix=np.eye(4),
            pts_instance_mask=np.arange(4),
            pts_semantic_mask=np.arange(4) + 10,
        )
    )
    torch.testing.assert_close(out["points"].tensor, points.tensor[[1, 3]])
    assert out["pts_instance_mask"].tolist() == [1, 3]
    assert out["pts_semantic_mask"].tolist() == [11, 13]
    np.testing.assert_array_equal(out["lidar_aug_matrix"], np.eye(4))

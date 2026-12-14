# Copyright (c) OpenMMLab. All rights reserved.
import numpy as np
import pytest
import torch

from mmengine.structures import BaseDataElement
from projects.bevformer_pillars.datasets.occ_data import LoadOcc3D
from projects.bevformer_pillars.datasets.transforms import ToKeyEgo
from projects.bevformer_pillars.evaluation.occ_metric import Occ3DMetric
from projects.bevformer_pillars.geometry.occ_grid import occupancy_window
from projects.bevformer_pillars.models.encoders.view_transform import (
    project_reference_points,
)
from projects.bevformer_pillars.models.heads.occ_head import FlashOCCHead2D


@pytest.mark.parametrize("dtype", (torch.float32, torch.float16))
def test_flashocc_rms_accepts_old_weights_and_bounds_large_hidden_values(dtype):
    legacy = FlashOCCHead2D(in_channels=2, hidden_channels=4, num_z=2, num_classes=3)
    with torch.no_grad():
        legacy.final_conv[0].weight.fill_(0.25)
        legacy.predictor[0].weight.fill_(0.25)
    normalized = FlashOCCHead2D(
        in_channels=2, hidden_channels=4, num_z=2, num_classes=3, predictor_rms=16,
    ).to(dtype=dtype)
    normalized.load_state_dict(legacy.state_dict(), strict=True)

    last_layer_inputs = []
    normalized.predictor[-1].register_forward_pre_hook(lambda _, args: last_layer_inputs.append(args[0]))
    bev = torch.full((1, 2, 3, 4), 512, dtype=dtype, requires_grad=True)
    logits = normalized(bev)
    assert logits.shape == (1, 3, 4, 2, 3)
    rms = last_layer_inputs[0].float().square().mean(dim=-1).sqrt()
    torch.testing.assert_close(rms, torch.full_like(rms, 16), atol=0.03, rtol=0)
    logits.float().square().mean().backward()
    assert torch.isfinite(logits).all() and torch.isfinite(bev.grad).all()


def test_occ_source_boundary_uses_same_index_for_class_and_visibility(tmp_path):
    path = tmp_path / "labels.npz"
    labels = np.arange(16, dtype=np.uint8).reshape(1, 1, 16)
    visible = np.ones_like(labels, dtype=bool)
    visible[..., 2] = False
    np.savez(path, semantics=labels, mask_camera=visible)
    bounds = [-0.1, -0.1, 0.1, 0.1, 0.1, 0.3]
    loader = LoadOcc3D(
        tmp_path,
        bounds,
        (1, 1),
        bounds,
        num_z=1,
        source_range=(-0.2, -0.2, -1, 0.2, 0.2, 5.4),
    )
    assert loader.centres[0, 0, 0, 2] == 0.2
    lidar2ego = np.eye(4)
    lidar2ego[:3, 3] = [0.9, 0.15, 1.85]
    sample = ToKeyEgo()(dict(occ_path=str(path), lidar2ego=lidar2ego))
    for dz, expected in [(-np.spacing(0.2), 255), (0.0, 3), (np.spacing(0.2), 3)]:
        aug = np.eye(4)
        aug[2, 3] = -dz
        gt = loader.annotations(dict(sample, lidar_aug_matrix=aug))
        assert gt.item() == expected


def test_occ_crop_respects_both_sides_of_a_representable_centre():
    bounds = [-30, -30, -5, 30, 80.4, 3]
    x = -29.7
    for edge, start in [
        (np.nextafter(x, -np.inf), 0),
        (x, 0),
        (np.nextafter(x, np.inf), 1),
    ]:
        (xs, _), _ = occupancy_window(bounds, [100, 184], (edge, -10, -28, 30))
        assert xs.start == start
    for edge, stop in [(-29.1, 1), (np.nextafter(-29.1, np.inf), 2)]:
        (xs, _), _ = occupancy_window(bounds, [100, 184], (-30, -10, edge, 30))
        assert xs.stop == stop


def test_occupancy_uses_ego_pose_augmented_centres_height_and_valid_mask(tmp_path):
    token = "test"
    path = tmp_path / "gts" / "scene" / token / "labels.npz"
    path.parent.mkdir(parents=True)
    labels = np.full((8, 8, 4), 17, dtype=np.uint8)
    visible = np.ones_like(labels)
    # Raw LiDAR point (.5, 1.5, -.5) in ego is (-.5, .5, .5).
    labels[3, 4, 2] = 4
    visible[3, 4, 3] = 0
    np.savez(path, semantics=labels, mask_camera=visible)
    bounds = [-2, -2, -1, 4, 2, 1]
    settings = dict(
        data_root=tmp_path,
        bev_grid_range=bounds,
        bev_shape=[6, 4],
        point_cloud_range=[-2, -2, -1, 3.2, 2, 1],
        num_z=2,
        source_range=[-4, -4, -2, 4, 4, 2],
        source_step=1,
    )
    loader = LoadOcc3D(**settings)
    pose = np.array([[0, -1, 0, 1], [1, 0, 0, 0], [0, 0, 1, 1], [0, 0, 0, 1.0]])
    # Rotate 90 degrees, mirror x, scale by 2 and translate in XYZ.
    aug = np.array([[0, 2, 0, -1.5], [2, 0, 0, -0.5], [0, 0, 2, 0.5], [0, 0, 0, 1.0]])
    sample = dict(
        token=token,
        scene_name="scene",
        lidar_points=dict(lidar2ego=pose),
        lidar_aug_matrix=aug,
    )
    result = loader.annotations(sample).numpy()
    # Transformed point is (1.5, .5, -.5): xy matches the query that projects into the camera.
    assert result.shape == (6, 4, 2) and result[3, 2, 0] == 4
    ref = torch.tensor([[[1.5, 0.5, -0.5, 1.0]]])
    proj = np.array([[2, 0, 0, 8], [0, 2, 0, 8], [0, 0, 0, 1.0]])
    img_aug = np.eye(4)
    img_aug[0, 0], img_aug[0, 3] = -1, 31
    meta = dict(
        sample, lidar2img=[proj], img_aug_matrix=[img_aug], view_shapes=[[32, 32]]
    )
    uv, seen, _ = project_reference_points(ref, [meta], (32, 32))
    assert seen.all()
    torch.testing.assert_close(uv.flatten() * 32, torch.tensor([22.5, 11.5]))
    assert np.all(result[-1] == 255)
    unaug = dict(sample, lidar_aug_matrix=np.eye(4), occ_path=str(path))
    raw = loader.annotations(unaug)
    assert raw[2, 3, 0] == 4 and raw[2, 3, 1] == 255
    assert raw[2, 2, 0] == 17
    near = LoadOcc3D(**settings, roi_xy=(-1, 0, 2, 2))
    torch.testing.assert_close(near.annotations(unaug), raw[1:4, 2:4])
    np.testing.assert_array_equal(near.annotations(sample).numpy(), result[1:4, 2:4])
    assert near.annotations(sample)[2, 0, 0] == 4
    far = dict(unaug, lidar_aug_matrix=np.eye(4))
    far["lidar_aug_matrix"][1, 3] = 100
    assert loader.annotations(far).eq(255).all()


@pytest.mark.parametrize(
    "roi_xy, xs, ys, conv_yx",
    [
        ((-10, -10, 10, 30), slice(33, 67), slice(33, 100), (69, 36)),
        ((-30, -10, 30, 30), slice(0, 100), slice(33, 100), (69, 100)),
        # Left/top canvas edges; exclude the x upper bound exactly on a centre.
        ((-29.7, 78.9, -28.5, 80.4), slice(0, 2), slice(181, 184), (4, 3)),
    ],
)
def test_flashocc_crops_features_and_preserves_boundary_logits_and_gradients(
    roi_xy, xs, ys, conv_yx
):
    settings = dict(in_channels=2, hidden_channels=4, num_z=2, num_classes=3)
    full = FlashOCCHead2D(**settings)
    crop = FlashOCCHead2D(
        **settings,
        roi_xy=roi_xy,
        bev_grid_range=(-30, -30, -5, 30, 80.4, 3),
        bev_shape=(100, 184),
    )
    crop.load_state_dict(full.state_dict())
    seen = []
    crop.final_conv.register_forward_pre_hook(
        lambda _, args: seen.append(tuple(args[0].shape[-2:]))
    )
    bev = torch.randn(2, 2, 100, 184, requires_grad=True)
    actual = crop(bev)
    expected = full(bev)[:, xs, ys]
    assert seen == [conv_yx]
    torch.testing.assert_close(actual, expected)
    direction = torch.randn_like(actual)
    torch.testing.assert_close(
        torch.autograd.grad(actual, bev, direction)[0],
        torch.autograd.grad(expected, bev, direction)[0],
    )


def test_fine_occ_samples_physical_centres_before_the_head():
    head = FlashOCCHead2D(
        in_channels=2,
        hidden_channels=4,
        num_z=2,
        num_classes=3,
        bev_grid_range=(-30, -30, -1, 80.4, 30, 5.4),
        bev_shape=(184, 100),
        roi_xy=(-10, -10, 30, 10),
        output_resolution=0.1,
    )
    x, y = torch.meshgrid(
        (torch.arange(184) + 0.5) * 0.6 - 30,
        (torch.arange(100) + 0.5) * 0.6 - 30,
        indexing="ij",
    )
    bev = torch.stack((x, y))[None].requires_grad_()
    sampled = []
    head.final_conv.register_forward_pre_hook(lambda _, args: sampled.append(args[0]))
    assert head(bev).shape == (1, 400, 200, 2, 3)
    assert head.output_grid_range == (-10, -10, -1, 30, 10, 5.4)
    assert head.input_xy == (slice(32, 101), slice(32, 68))
    assert head.resize[0] == (6, 6) and head.sampling_grid is None
    assert sampled[0].shape == (1, 2, 202, 402)  # one fine cell of convolution context
    expected_y, expected_x = torch.meshgrid(
        (torch.arange(200) + 0.5) * 0.1 - 10,
        (torch.arange(400) + 0.5) * 0.1 - 10,
        indexing="ij",
    )
    torch.testing.assert_close(
        sampled[0][0, :, 1:-1, 1:-1],
        torch.stack((expected_x, expected_y)),
        atol=1e-5,
        rtol=0,
    )
    grad = torch.autograd.grad(sampled[0][0, 0, 1, 1], bev)[0][0, 0]
    weights = torch.tensor([1 / 12, 11 / 12])
    assert grad.count_nonzero() == 4
    torch.testing.assert_close(
        grad[32:34, 32:34], weights.outer(weights), atol=3e-6, rtol=0
    )


@pytest.mark.parametrize("roi", [(2.5, 1.5, 6.25, 5.5), (0, 5.5, 2.75, 7), None])
def test_coarse_convolution_and_roi_sampling_match_the_full_bev(roi):
    settings = dict(in_channels=2, hidden_channels=4, num_z=2, num_classes=3)
    old = FlashOCCHead2D(**settings)
    head = FlashOCCHead2D(
        **settings,
        bev_grid_range=(0, 0, -1, 9, 7, 1),
        bev_shape=(9, 7),
        roi_xy=roi,
        output_resolution=0.25,
        conv_before_resize=True,
    )
    head.load_state_dict(old.state_dict(), strict=True)
    bev = torch.randn(2, 2, 9, 7, requires_grad=True)
    xs, ys = head.output_xy
    full = torch.nn.functional.interpolate(
        old.final_conv(bev.transpose(2, 3)), scale_factor=4, mode="bilinear", align_corners=False
    )
    expected = old.predictor(full.permute(0, 3, 2, 1)[:, xs, ys]).unflatten(-1, (2, 3))
    actual = head(bev)
    assert head.sampling_grid.shape == (ys.stop - ys.start, xs.stop - xs.start, 2)
    assert head.resize is None and head.inner_xy is None
    torch.testing.assert_close(actual, expected)
    direction = torch.randn_like(actual)
    torch.testing.assert_close(
        torch.autograd.grad(actual, bev, direction)[0],
        torch.autograd.grad(expected, bev, direction)[0],
    )


@pytest.mark.parametrize(
    "roi, coarse_xy",
    [
        ((1.2, 0.6, 4.2, 2.4), (slice(2, 7), slice(1, 4))),
        ((0.0, 1.8, 3.6, 4.2), (slice(0, 6), slice(3, 7))),
    ],
)
def test_aligned_occ_resizes_only_valid_coarse_features(roi, coarse_xy):
    settings = dict(in_channels=2, hidden_channels=4, num_z=2, num_classes=3)
    full = FlashOCCHead2D(**settings).double()
    head = FlashOCCHead2D(
        **settings,
        bev_grid_range=(0, 0, -1, 5.4, 4.2, 1),
        bev_shape=(9, 7),
        roi_xy=roi,
        output_resolution=0.2,
        upsample_aligned_roi=True,
    ).double()
    head.load_state_dict(full.state_dict(), strict=True)
    assert head.sampling_grid is None and head.resize == ((3, 3), None)
    coarse = []
    head.final_conv.register_forward_hook(lambda _, args, output: coarse.append(output))
    bev = torch.randn(2, 2, 9, 7, dtype=torch.float64, requires_grad=True)
    actual = head(bev)
    xs, ys = coarse_xy
    reference = full.final_conv(bev.transpose(2, 3))[:, :, ys, xs]
    torch.testing.assert_close(coarse[0], reference)
    fine = torch.nn.functional.interpolate(reference, scale_factor=3, mode="bilinear", align_corners=False)
    expected = full.predictor(fine.permute(0, 3, 2, 1)).unflatten(-1, (2, 3))
    torch.testing.assert_close(actual, expected)
    direction = torch.randn_like(actual)
    torch.testing.assert_close(
        torch.autograd.grad(actual, bev, direction)[0],
        torch.autograd.grad(expected, bev, direction)[0],
    )


def test_aligned_occ_rejects_a_partial_coarse_roi():
    with pytest.raises(ValueError, match="ROI edges on shared BEV cell boundaries"):
        FlashOCCHead2D(
            bev_grid_range=(0, 0, -1, 5.4, 4.2, 1),
            bev_shape=(9, 7),
            roi_xy=(0.2, 0.6, 4.2, 2.4),
            output_resolution=0.2,
            upsample_aligned_roi=True,
        )


def test_coarse_geometry_uses_valid_voxel_fraction_and_only_runs_in_training():
    head = FlashOCCHead2D(
        in_channels=2, hidden_channels=4, num_z=2, num_classes=3, free_class=0,
        bev_grid_range=(0, 0, -1, 1.2, 0.6, 1), bev_shape=(2, 1),
        output_resolution=0.2, upsample_aligned_roi=True, coarse_geometry_weight=0.2,
    )
    with torch.no_grad():
        head.final_conv[0].weight.fill_(0.1)
        head.final_conv[0].bias.fill_(1.0)
        head.coarse_geometry.weight.fill_(0.125)
        head.coarse_geometry.bias.copy_(torch.tensor([-0.1, 0.2]))
    encodings, geometry = [], []
    head.final_conv.register_forward_hook(lambda _, args, output: encodings.append(output))
    head.coarse_geometry.register_forward_hook(lambda _, args, output: geometry.append(output))
    bev = torch.ones(1, 2, 2, 1, requires_grad=True)
    labels = torch.full((6, 3, 2), 255, dtype=torch.uint8)
    labels[0, :, 0] = torch.tensor([0, 1, 2])
    labels[1, 1, 1] = 0
    labels[3, :2, 1] = torch.tensor([1, 2])
    sample = BaseDataElement(gt_occ_semantics=labels)

    losses = head.loss(bev, [sample])
    assert len(encodings) == len(geometry) == 1
    coarse = geometry[0][0, :, 0]
    logits = torch.stack((coarse[0, 0], coarse[1, 0], coarse[1, 1]))
    expected = 0.2 * torch.nn.functional.binary_cross_entropy_with_logits(
        logits, logits.new_tensor([2 / 3, 0, 1]),
    )
    loss = losses["occ.loss_coarse_geometry"]
    torch.testing.assert_close(loss, expected)
    assert torch.autograd.grad(loss, bev)[0].abs().sum() > 0

    empty = BaseDataElement(gt_occ_semantics=torch.full_like(labels, 255))
    ignored = head.loss(bev, [empty])["occ.loss_coarse_geometry"]
    assert ignored.item() == 0 and ignored.requires_grad
    geometry.clear()
    assert head.eval().predict(bev).shape == (1, 6, 3, 2)
    assert set(head.loss(bev, [sample])) == {"occ.loss_ce"}
    assert geometry == []


@pytest.mark.parametrize(
    "resolution, roi",
    [
        (0.25, (-0.8, -1.1, 0.4, 0.45)),
        (0.25, (-1.4, -2, -1.35, -1.0)),
        (0.1, (-1.5, -2, -1.31, -1.0)),
    ],
)
def test_resized_crop_matches_full_grid_logits_and_gradients(resolution, roi):
    settings = dict(
        in_channels=2,
        hidden_channels=4,
        num_z=2,
        num_classes=3,
        bev_grid_range=(-1.5, -2, -1, 1.5, 2, 1),
        bev_shape=(5, 8),
        output_resolution=resolution,
    )
    full = FlashOCCHead2D(**settings)
    crop = FlashOCCHead2D(**settings, roi_xy=roi)
    crop.load_state_dict(full.state_dict(), strict=True)
    bev = torch.randn(2, 2, 5, 8, requires_grad=True)
    x = -1.5 + (torch.arange(round(3 / resolution)) + 0.5) * resolution
    y = -2 + (torch.arange(round(4 / resolution)) + 0.5) * resolution
    expected = full(bev)[:, (x >= roi[0]) & (x < roi[2])][
        :, :, (y >= roi[1]) & (y < roi[3])
    ]
    result = crop(bev)
    torch.testing.assert_close(result, expected)
    direction = torch.randn_like(result)
    torch.testing.assert_close(
        torch.autograd.grad(result, bev, direction)[0],
        torch.autograd.grad(expected, bev, direction)[0],
    )


@pytest.mark.parametrize("augmentation", ("none", "planar", "tilted"))
def test_fine_labels_and_evaluator_use_source_voxels(tmp_path, augmentation):
    path = tmp_path / "labels.npz"
    labels = (np.arange(32).reshape(4, 4, 2) % 17).astype(np.uint8)
    mask = np.ones_like(labels, dtype=bool)
    mask[1, 2] = False
    np.savez(path, semantics=labels, mask_camera=mask)
    settings = dict(
        data_root=tmp_path,
        bev_grid_range=(-1.2, -1.2, -0.4, 1.2, 1.2, 0.4),
        bev_shape=(4, 4),
        roi_xy=(-0.6, -0.9, 0.8, 0.6),
        output_resolution=0.1,
        point_cloud_range=(-1.2, -1.2, -0.4, 1.2, 1.2, 0.4),
        source_range=(-0.8, -0.8, -0.4, 0.8, 0.8, 0.4),
        source_step=0.4,
        num_z=2,
    )
    aug = np.array(
        [[0, -1.2, 0, 0.13], [-1.2, 0, 0, 0.15], [0, 0, 1.2, 0.1], [0, 0, 0, 1]]
    )
    pose = np.array([[0, -1, 0, 0.41], [1, 0, 0, -0.08], [0, 0, 1, 0.05], [0, 0, 0, 1]])
    if augmentation == "none":
        pose = aug = np.eye(4)
    elif augmentation == "tilted":
        c, s = np.cos(0.2), np.sin(0.2)
        pose[:3, :3] = np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) @ pose[:3, :3]
    sample = dict(
        occ_path=path,
        lidar_aug_matrix=aug,
        bev_frame="ego",
        bev2ego=pose,
        lidar2ego=np.eye(4),
    )
    loader = LoadOcc3D(**settings)
    target = loader.annotations(sample)
    x, y, z = np.meshgrid(
        -0.55 + np.arange(14) * 0.1,
        -0.85 + np.arange(15) * 0.1,
        [-0.2, 0.2],
        indexing="ij",
    )
    points = np.stack((x, y, z, np.ones_like(z)), axis=-1).reshape(-1, 4)
    ego = (pose @ np.linalg.solve(aug, points.T))[:3].T
    indices = np.floor((ego - [-0.8, -0.8, -0.4]) / 0.4).astype(int)
    valid = ((indices >= 0) & (indices < [4, 4, 2])).all(1)
    expected = np.full(len(points), 255, dtype=np.uint8)
    select = tuple(indices[valid].T)
    expected[valid] = np.where(mask[select], labels[select], 255)
    np.testing.assert_array_equal(target, expected.reshape(14, 15, 2))
    # Several fine cells in a single shared 0.6 m cell read different source labels.
    assert torch.unique(target[:6, 2:8, 0]).numel() > 1
    assert (~valid).any() and (~mask[select]).any()
    metric = Occ3DMetric(dict(type=LoadOcc3D, **settings))
    metric.process(
        None,
        [
            dict(
                sample,
                pred_occ_semantics=target,
                occ_grid_range=loader.output_grid_range,
            )
        ],
    )
    assert metric.evaluate(1)["occ/mIoU"] == 1


def _check_distributed_occ_loss(rank, init_method, class_weights, lovasz_weight):
    torch.distributed.init_process_group(
        "gloo", init_method=init_method, rank=rank, world_size=2
    )
    try:
        torch.manual_seed(42)
        head = FlashOCCHead2D(
            in_channels=2, hidden_channels=4, num_z=1, num_classes=3,
            class_weights=class_weights, lovasz_weight=lovasz_weight,
        )
        bev = torch.randn(2, 2, 2, 2)
        for valid_counts in [(1, 4), (0, 1), (0, 0)]:
            gt = torch.full((2, 2, 2, 1), 255, dtype=torch.long)
            for i, n in enumerate(valid_counts):
                gt[i].view(-1)[:n] = i
            sample = BaseDataElement(gt_occ_semantics=gt[rank])
            loss = head.loss(bev[rank : rank + 1], [sample])["occ.loss_ce"]
            param = head.predictor[-1].bias
            grad = torch.autograd.grad(loss, param)[0]
            # DDP averages each parameter's gradient across its replicas.
            torch.distributed.all_reduce(grad)
            grad /= 2
            summed = torch.nn.functional.cross_entropy(
                head(bev).reshape(-1, 3),
                gt.flatten(),
                weight=head.class_weights,
                ignore_index=255,
                reduction="sum",
            )
            weights = class_weights if class_weights is not None else (1, 1, 1)
            total_weight = sum(n * w for n, w in zip(valid_counts, weights))
            expected = torch.autograd.grad(summed / (total_weight or 1), param)[0]
            torch.testing.assert_close(grad, expected)
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.skipif(
    not torch.distributed.is_gloo_available(), reason="CPU Gloo unavailable"
)
@pytest.mark.parametrize("class_weights", (None, (0.8, 2.0, 1.5)))
@pytest.mark.parametrize("lovasz_weight", (0.0, 0.5))
def test_occ_loss_weights_valid_voxels_across_ranks(tmp_path, class_weights, lovasz_weight):
    torch.multiprocessing.spawn(
        _check_distributed_occ_loss, args=((tmp_path / "gloo").as_uri(), class_weights, lovasz_weight), nprocs=2
    )


@pytest.mark.parametrize("class_weights", (None, (0.8, 2.0, 1.5)))
@pytest.mark.parametrize("lovasz_weight", (0.0, 0.5))
def test_flashocc_voxel_ce_matches_pytorch_loss_and_gradient(class_weights, lovasz_weight, monkeypatch):
    head = FlashOCCHead2D(
        in_channels=2, hidden_channels=4, num_z=2, num_classes=3,
        class_weights=class_weights, lovasz_weight=lovasz_weight,
    )
    generator = torch.Generator().manual_seed(31)
    labels = torch.randint(3, (2, 23, 17, 2), generator=generator)
    labels[:, ::3] = 255
    logits = torch.randn(*labels.shape, 3, generator=generator, requires_grad=True)
    monkeypatch.setattr(head, "forward", lambda _: logits)
    samples = [BaseDataElement(gt_occ_semantics=target) for target in labels]

    actual = head.loss(None, samples)["occ.loss_ce"]
    expected = torch.nn.functional.cross_entropy(
        logits.reshape(-1, 3), labels.flatten(), weight=head.class_weights, ignore_index=255
    )
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, logits)[0], torch.autograd.grad(expected, logits)[0])


@pytest.mark.parametrize(
    "target, expected", [([1, 0, 255], 0.225), ([0, 0, 255], 0.0), ([255, 255, 255], 0.0)]
)
def test_flashocc_lovasz_counts_free_negatives_and_ignores_unsupervised_voxels(
    target, expected, monkeypatch
):
    head = FlashOCCHead2D(num_z=1, num_classes=3, free_class=0, lovasz_weight=0.5)
    probabilities = torch.tensor([[0.1, 0.8, 0.1], [0.2, 0.7, 0.1], [0.01, 0.98, 0.01]])
    logits = probabilities.log().reshape(1, 3, 1, 1, 3).requires_grad_()
    monkeypatch.setattr(head, "forward", lambda _: logits)
    sample = BaseDataElement(gt_occ_semantics=torch.tensor(target).reshape(3, 1, 1))

    losses = head.loss(None, [sample])
    lovasz = losses["occ.loss_lovasz"]
    assert lovasz.item() == pytest.approx(expected)
    grad = torch.autograd.grad(lovasz, logits)[0].reshape(3, 3)
    assert torch.isfinite(grad).all()
    if expected:
        assert grad[0, 1] < 0 and grad[1, 1] > 0
        assert grad[2].eq(0).all()
    else:
        assert grad.eq(0).all()


def test_flashocc_axis_loss_mask_and_iou(tmp_path):
    head = FlashOCCHead2D(in_channels=2, hidden_channels=4, num_z=2, num_classes=3)
    # The only supervised voxel must have an active ReLU to test its gradient.
    with torch.no_grad():
        head.final_conv[0].weight.fill_(0.25)
        head.final_conv[0].bias.zero_()
    bev = torch.ones(1, 2, 3, 5, requires_grad=True)
    logits = head(bev)
    assert logits.shape == (1, 3, 5, 2, 3)
    gt = torch.full((3, 5, 2), 255, dtype=torch.uint8)
    gt[1, 4, 0] = 1
    sample = BaseDataElement(gt_occ_semantics=gt)
    loss = head.loss(bev, [sample])["occ.loss_ce"]
    torch.testing.assert_close(loss, -logits[0, 1, 4, 0].log_softmax(-1)[1])
    loss.backward()
    assert torch.isfinite(bev.grad).all() and bev.grad.abs().sum() > 0
    gt.fill_(255)
    ignored = head.loss(bev, [sample])["occ.loss_ce"]
    assert ignored.item() == 0 and torch.autograd.grad(ignored, bev)[0].eq(0).all()
    torch.testing.assert_close(head.predict(bev), logits.argmax(-1).byte())
    metric = Occ3DMetric(
        target=dict(
            type=LoadOcc3D,
            data_root=str(tmp_path),
            bev_grid_range=[0, 0, 0, 3, 5, 2],
            bev_shape=[3, 5],
            point_cloud_range=[0, 0, 0, 3, 5, 2],
            num_z=2,
        ),
        num_classes=3,
    )
    y = torch.full_like(gt, 255)
    pred = torch.zeros_like(gt)
    y.flatten()[:4] = torch.tensor([0, 0, 1, 2])
    pred.flatten()[:4] = torch.tensor([0, 1, 1, 2])
    metric.process(None, [dict(gt_occ_semantics=y, pred_occ_semantics=pred)])
    assert metric.evaluate(1)["occ/mIoU"] == pytest.approx(0.5)


@pytest.mark.parametrize("label, prediction", [(0, 3), (1, -1), (3, 0)])
def test_occ_metric_rejects_out_of_range_supervised_classes(tmp_path, label, prediction):
    bounds = [0, 0, 0, 1, 1, 1]
    metric = Occ3DMetric(
        target=dict(type=LoadOcc3D, data_root=tmp_path, bev_grid_range=bounds,
                    bev_shape=[1, 1], point_cloud_range=bounds, num_z=1),
        num_classes=3,
    )
    pred = torch.full((1, 1, 1), prediction)
    with pytest.raises(ValueError, match="class indices"):
        metric.process(None, [dict(gt_occ_semantics=torch.full_like(pred, label), pred_occ_semantics=pred)])
    assert not metric.results
    metric.process(None, [dict(gt_occ_semantics=torch.full_like(pred, 255), pred_occ_semantics=pred)])
    assert metric.results[0].sum() == 0


@pytest.mark.parametrize("resolution, scale", [(None, 1), (0.25, 4)])
def test_full_grid_and_near_field_labels_score_the_same_cells(
    tmp_path, resolution, scale
):
    bounds = (0, 0, -1, 6, 8, 1)
    geometry = dict(
        bev_grid_range=bounds,
        bev_shape=(6, 8),
        roi_xy=(1, 2, 4, 6),
        num_z=2,
        output_resolution=resolution,
    )
    head = FlashOCCHead2D(**geometry, in_channels=2, hidden_channels=4, num_classes=3)
    bev = torch.randn(1, 2, 6, 8)
    full = (
        torch.arange(6 * 8 * scale**2 * 2).reshape(6 * scale, 8 * scale, 2) % 3
    ).byte()
    near = full[scale : 4 * scale, 2 * scale : 6 * scale]

    def loss(labels):
        return head.loss(bev, [BaseDataElement(gt_occ_semantics=labels)])["occ.loss_ce"]

    torch.testing.assert_close(loss(full), loss(near))
    metric = Occ3DMetric(
        target=dict(
            **geometry, type=LoadOcc3D, data_root=tmp_path, point_cloud_range=bounds
        ),
        num_classes=3,
    )
    sample = dict(
        gt_occ_semantics=full,
        pred_occ_semantics=near,
        occ_grid_range=head.output_grid_range,
    )
    metric.process(None, [sample])
    assert metric.evaluate(1)["occ/mIoU"] == 1.0
    with pytest.raises(ValueError, match="physical grid bounds"):
        metric.process(None, [dict(sample, occ_grid_range=(2, 2, -1, 5, 6, 1))])
    coarse = near[::2, ::2]
    with pytest.raises(ValueError, match="XYZ shape"):
        metric.process(
            None, [dict(sample, gt_occ_semantics=coarse, pred_occ_semantics=coarse)]
        )

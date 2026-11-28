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


def test_fine_labels_and_evaluator_use_augmented_source_voxels(tmp_path):
    path = tmp_path / "labels.npz"
    labels = (np.arange(32).reshape(4, 4, 2) % 17).astype(np.uint8)
    mask = np.ones_like(labels, dtype=bool)
    mask[1, 2] = False
    np.savez(path, semantics=labels, mask_camera=mask)
    settings = dict(
        data_root=tmp_path,
        bev_grid_range=(-1.2, -1.2, -0.4, 1.2, 1.2, 0.4),
        bev_shape=(4, 4),
        roi_xy=(-0.6, -0.8, 0.8, 0.6),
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
        -0.75 + np.arange(14) * 0.1,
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
    np.testing.assert_array_equal(target, expected.reshape(14, 14, 2))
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


def _check_distributed_occ_loss(rank, init_method):
    torch.distributed.init_process_group(
        "gloo", init_method=init_method, rank=rank, world_size=2
    )
    try:
        torch.manual_seed(42)
        head = FlashOCCHead2D(in_channels=2, hidden_channels=4, num_z=1, num_classes=3)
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
                ignore_index=255,
                reduction="sum",
            )
            expected = torch.autograd.grad(summed / max(sum(valid_counts), 1), param)[0]
            torch.testing.assert_close(grad, expected)
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.skipif(
    not torch.distributed.is_gloo_available(), reason="CPU Gloo unavailable"
)
def test_occ_loss_weights_valid_voxels_across_ranks(tmp_path):
    torch.multiprocessing.spawn(
        _check_distributed_occ_loss, args=((tmp_path / "gloo").as_uri(),), nprocs=2
    )


def test_flashocc_axis_loss_mask_and_iou(tmp_path):
    head = FlashOCCHead2D(in_channels=2, hidden_channels=4, num_z=2, num_classes=3)
    bev = torch.randn(1, 2, 3, 5, requires_grad=True)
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

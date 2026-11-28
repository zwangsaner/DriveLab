# Copyright (c) OpenMMLab. All rights reserved.
from copy import deepcopy

import numpy as np
import torch

from mmdet3d.registry import MODELS, TASK_UTILS
from mmdet3d.structures import LiDARInstance3DBoxes, LiDARPoints
from mmengine.dataset import Compose
from projects.bevformer_pillars import PointToPillars
from projects.bevformer_pillars.datasets.transforms import FilterLidarRange
from projects.bevformer_pillars.models.encoders.pillar import PillarAreaPool


def test_roi_in_training_pillars_and_decoded_boxes(cfg):
    xyz = torch.tensor(
        [
            [-30, 1, 0],
            [1, -30, 0],
            [80, 0, 0],
            [0, 30, 0],
            [0, 0, -1],
            [1, 1, 5.4],
            [79.999, 0, 0],
            [0, 29.999, 0],
            [2, 2, -1.25],  # The point is below the range; the box centre is inside.
            [3, 2, 4.9],  # The point is inside; the box centre is exactly at the top.
            [4, 2, -1.5],
            [5, 2, -1.501],
        ]
    )
    ids = torch.arange(len(xyz))
    points = torch.cat([xyz, ids[:, None], torch.zeros(len(xyz), 1)], dim=1)
    boxes = torch.cat(
        [xyz, xyz.new_tensor([1, 1, 1, 0, 0, 0]).repeat(len(xyz), 1)], dim=1
    )
    expected_points = [0, 1, 4, 6, 7, 9]
    expected_boxes = [0, 1, 4, 6, 7, 8, 10]
    for pipe in (cfg.train_pipeline, cfg.test_pipeline):
        crop = Compose([next(t for t in pipe if t.type is FilterLidarRange)])
        out = crop(
            dict(
                points=LiDARPoints(points.clone(), points_dim=5),
                gt_bboxes_3d=LiDARInstance3DBoxes(boxes.clone(), box_dim=9),
                gt_labels_3d=ids.numpy(),
                pts_semantic_mask=ids.numpy(),
            )
        )
        assert out["pts_semantic_mask"].tolist() == expected_points
        assert out["points"].tensor[:, 3].tolist() == expected_points
        assert out["gt_labels_3d"].tolist() == expected_boxes
    packed, counts, _ = MODELS.build(cfg.model.pillar_layer)([points])
    assert packed[:, 0, 3].tolist() == expected_points and counts.eq(1).all()

    coder = TASK_UTILS.build(cfg.model.bbox_head.bbox_coder)
    encoded = coder.encode(boxes)
    assert encoded[4, :2].tolist() == [50, 50]
    center = encoded[:, :2].T[None].clone()
    dims = encoded[:, 3:6].T[None].clone()
    args = (
        torch.ones(1, 1, len(boxes)),
        encoded[:, 6:8].T[None],
        dims,
        center,
        encoded[:, 2][None, None],
        None,
    )
    for _ in range(2):
        decoded = coder.decode(*args, filter=True)[0]["bboxes"]
        torch.testing.assert_close(
            decoded[:, :3], xyz[expected_boxes], atol=6e-6, rtol=0
        )
    assert torch.equal(center[0].T, encoded[:, :2]) and torch.equal(
        dims[0].T, encoded[:, 3:6]
    )


def test_fractional_origin_does_not_wrap_a_point_below_the_lower_edge():
    layer = PointToPillars([0.1, 0.1], [-0.3, -0.1, -1, 0.3, 0.3, 1], 4, 10)
    lower = np.float32(-0.3)
    inside = np.nextafter(lower, np.float32(0)).item()
    points = torch.tensor(
        [[lower.item(), 0, 0, 1, 0], [inside, 0, 0, 2, 0], [0, 0, 0, 3, 0]]
    )
    packed, counts, coords = layer([points])
    assert packed[:, 0, 3].tolist() == [2, 3] and counts.tolist() == [1, 1]
    assert coords[:, [3, 2]].tolist() == [[0, 1], [3, 1]]


def test_xy_packing_preserves_height_and_point_order():
    layer = PointToPillars(
        pillar_size=(0.5, 0.5),
        point_cloud_range=(-1, -1, -5, 1, 0.5, 3),
        max_points_per_pillar=2,
        max_pillars=(2, 3),
    )
    points = torch.tensor(
        [
            [0.8, 0.3, -5.0, 1.0, 0.0],
            [-1.0, -1.0, 0.2, 2.0, 0.0],
            [0.8, 0.3, 2.99, 3.0, 0.1],
            [0.1, -0.2, 0.0, 4.0, 0.2],
            [0.8, 0.3, 0.0, 5.0, 0.3],
            [0.2, -0.8, 3.0, 6.0, 0.0],
            [1.0, 0.0, 0.0, 7.0, 0.0],
            [0.0, 0.5, 0.0, 8.0, 0.0],
            [-0.8, -0.8, -5.1, 9.0, 0.0],
        ]
    )
    features, counts, coords = layer([points[:0], points])
    assert coords.tolist() == [[1, 0, 2, 3], [1, 0, 0, 0]]
    assert counts.tolist() == [2, 1]
    torch.testing.assert_close(features[0], points[[0, 2]])
    torch.testing.assert_close(features[1, 0], points[1])
    assert features[1, 1].count_nonzero() == 0

    features, counts, coords = layer.eval()([points])
    assert coords.tolist() == [[0, 0, 2, 3], [0, 0, 0, 0], [0, 0, 1, 2]]
    assert counts.tolist() == [2, 1, 1]
    torch.testing.assert_close(features[2, 0], points[3])
    features, counts, coords = layer([points[:0], points[5:]])
    assert features.shape == (0, 2, 5) and coords.shape == (0, 4)
    assert counts.numel() == 0


def test_legacy_single_height_config_uses_xy_pillars(cfg):
    config = deepcopy(cfg.model)
    grouping = config.pop("pillar_layer")
    config.data_preprocessor.update(
        voxel=True,
        voxel_type="hard",
        voxel_layer=dict(
            voxel_size=config.pts_voxel_encoder.voxel_size,
            point_cloud_range=grouping.point_cloud_range,
            max_num_points=grouping.max_points_per_pillar,
            max_voxels=grouping.max_pillars,
        ),
    )
    model = MODELS.build(config)
    assert isinstance(model.pillar_layer, PointToPillars)
    assert model.pillar_layer.grid_shape == (368, 200)
    assert not model.data_preprocessor.voxel
    assert not hasattr(model.data_preprocessor, "voxel_layer")


def test_fractional_pillar_footprint_and_front_boundary(cfg):
    pool = PillarAreaPool(
        (0.25, 0.25),
        (440, 240),
        cfg.bev_grid_range,
        cfg.bev_shape,
        cfg.point_cloud_range,
    )
    pillars = torch.ones(1, 1, 240, 440)
    pooled = pool(pillars)
    assert pooled.shape == (1, 1, 100, 184)
    torch.testing.assert_close(pooled[..., :-1], torch.ones_like(pooled[..., :-1]))
    # Only [79.8, 80.0] of the last forward column contains LiDAR evidence.
    torch.testing.assert_close(pooled[..., -1], torch.full_like(pooled[..., -1], 1 / 3))

    # At a shared 3 m grid edge this pillar crosses the next 0.6 m
    # boundary on both axes. Check off-origin XY indexing and gradients.
    pillars.zero_()
    pillars[0, 0, 14, 26] = 1.0
    pillars.requires_grad_()
    pooled = pool(pillars)
    expected = torch.zeros_like(pooled)
    lengths = torch.tensor([0.1, 0.15])
    expected[0, 0, 5:7, 10:12] = torch.outer(lengths, lengths) / 0.6**2
    torch.testing.assert_close(pooled, expected)
    pooled.sum().backward()
    torch.testing.assert_close(
        pillars.grad[0, 0, 14, 26], torch.tensor(0.25**2 / 0.6**2)
    )

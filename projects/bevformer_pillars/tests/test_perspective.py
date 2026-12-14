# Copyright (c) OpenMMLab. All rights reserved.
import numpy as np
import torch

from projects.bevformer_pillars.models.encoders.view_transform import augmented_camera_projection
from projects.bevformer_pillars.models.heads.perspective_head import Perspective3DHead
from projects.bevformer_pillars.tests.helpers import build_small_model, image_meta


def test_perspective_lifts_centres_through_both_augmentations():
    head = Perspective3DHead(in_channels=8, num_classes=10)
    intrinsic = np.array([[40, 0, 47], [0, 40, 31], [0, 0, 1]])
    camera = np.array([[0, -1, 0, 0.2], [0, 0, -1, 1.0], [1, 0, 0, -0.5]])
    raw_projection = intrinsic @ camera
    meta = image_meta([raw_projection, raw_projection], 64, 96)
    meta["lidar_aug_matrix"] = np.array([
        [0, -1.2, 0, 2], [-1.2, 0, 0, -1], [0, 0, 1.2, 0.4], [0, 0, 0, 1],
    ])
    meta["img_aug_matrix"][0, 0] = [-0.75, 0, 0, 80]
    meta["img_aug_matrix"][0, 1] = [0, 0.8, 0, 3]
    meta["view_shapes"][1] = [8, 8]
    physical = np.array([8.0, 2.0, 0.4, 1.0])
    expected = (meta["lidar_aug_matrix"] @ physical)[:2]
    u, v, depth = raw_projection @ physical
    grid = torch.tensor([(-0.75 * u / depth + 80.5) / 8, (0.8 * v / depth + 3.5) / 8], dtype=torch.float32)
    col, row = grid.long()
    projection, sizes = augmented_camera_projection([meta], grid.device)

    y, x = torch.meshgrid(torch.arange(8), torch.arange(12), indexing="ij")
    cells = torch.stack((x, y), dim=-1).reshape(-1, 2) + 0.5
    stride = torch.tensor([8.0, 8.0])
    valid = (cells * stride < sizes[..., None, :]).all(-1)
    logits = torch.full((2, 10, 8, 12), -torch.inf)
    logits[0, 3, row, col] = 10
    logits[1, 0, row, col] = 20   # This anchor is in image padding.
    regression = torch.zeros(1, 2, len(cells), 8)
    pixel = row * 12 + col
    regression[0, 0, pixel, :2] = grid - cells[pixel]
    regression[0, 0, pixel, 2] = torch.tensor(depth / head.depth_scale).log()
    quality = torch.zeros(1, 2, len(cells))
    xy, labels, scores = head._proposals(
        logits, regression, quality, projection, sizes, cells, stride, valid,
        (-20, -20, -3, 20, 20, 3), 2,
    )
    torch.testing.assert_close(xy[0, 0], torch.tensor(expected, dtype=torch.float32))
    assert labels[0, 0] == 3 and scores[0, 0] > 0 and scores[0, 1] == 0


def test_hybrid_queries_use_camera_centres_and_fall_back_to_bev(cfg):
    head = build_small_model(cfg, 12, 8).bbox_head.eval()
    positions = []

    def capture(_, args, kwargs):
        positions.append(kwargs["query_pos"].clone())

    hook = head.decoder[0].register_forward_pre_hook(capture, with_kwargs=True)
    xy = torch.tensor([[[2.25, 1.5], [100, 100]]])
    labels = torch.tensor([[4, 5]])
    features = [torch.randn(1, head.in_channels, 12, 8)]
    with torch.no_grad():
        head(features, [{}], perspective=(xy, labels, torch.zeros(1, 2)))
        result = head(features, [{}], perspective=(xy, labels, torch.ones(1, 2)))
    hook.remove()
    reference, hybrid = positions
    torch.testing.assert_close(hybrid[:, :-2], reference[:, :-2])
    torch.testing.assert_close(hybrid[:, -1], reference[:, -1])
    torch.testing.assert_close(hybrid[:, -2], xy[:, 0] / cfg.bev_resolution)
    assert head.query_labels[0, -2] == 4
    assert result[0][0]["center"].shape[-1] == head.num_proposals

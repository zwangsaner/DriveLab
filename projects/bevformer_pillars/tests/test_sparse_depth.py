import pytest
import torch

from projects.bevformer_pillars.models.heads.sparse_depth_head import SparseCameraDepthHead, sparse_depth_targets
from projects.bevformer_pillars.tests.helpers import image_meta


def test_sparse_depth_uses_nearest_keyframe_return_and_valid_image_cells():
    canvas, grid = (12, 16), (3, 4)
    calibration = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]
    first = image_meta([calibration], 10, 10)
    second = image_meta([calibration], *canvas)
    second["lidar_aug_matrix"][:3, 3] = [3, -0.5, 1]
    second["img_aug_matrix"][0, 0, [0, 3]] = [-1, 15]
    points = [torch.tensor([
        [4, 4, 2, 0, 0],
        [9, 9, 3, 0, 0],
        [1, 1, 1, 0, 0.1],
        [0, 0, -1, 0, 0],
        [18, 4, 2, 0, 0],  # In-image point with a feature-cell centre in padding.
        [25, 4, 2, 0, 0],
        [2, 12, 2, 0, 0],
    ]), torch.tensor([[17, 5.5, 3, 0, 0]])]

    target = sparse_depth_targets(points, [first, second], canvas, grid)
    expected = torch.full((2, 1, *grid), float("inf"))
    expected[0, 0, :2, 0] = 2
    expected[1, 0, 0, 2] = 2
    torch.testing.assert_close(target, expected)


@pytest.mark.parametrize("observed", [False, True])
def test_sparse_depth_loss_trains_features_and_handles_empty_frames(observed):
    canvas = (12, 16)
    calibration = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]
    meta = image_meta([calibration], *canvas)
    features = torch.randn(1, 1, 8, 3, 4, requires_grad=True)
    head = SparseCameraDepthHead(in_channels=8)
    scan = torch.tensor([[4, 4, 2, 0, 0]])
    points = [scan if observed else scan[:0]]

    loss = head.loss(features, points, [meta], canvas)["loss_lidar_depth"]
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(features.grad).all()
    assert bool(features.grad.ne(0).any()) is observed
    assert all(parameter.grad is not None for parameter in head.parameters())

"""Geometry and masking checks for the static camera deployment probes."""

import numpy as np
import pytest
import torch

from projects.sparse_camera.tools.analyze_camera_queries import _occupied_blocks
from projects.sparse_camera.tools.analyze_occ_capacity import SHAPE, best_coverage, frame_histograms
from projects.sparse_camera.tools.probe_mdc_camera import CameraEncoder, ProjectAndSample


@pytest.mark.parametrize("depth", [18, 34, 50, 101])
def test_encoder_preserves_static_head_inputs(depth):
    with torch.device("meta"):
        model = CameraEncoder(depth).eval()
        p3, p4 = model(torch.empty(6, 3, 256, 704))
    assert p3.shape == (6, 128, 32, 88)
    assert p4.shape == (6, 128, 16, 44)


def test_block_budget_counts_partial_edges_and_empty_scene():
    occupancy = np.zeros((201, 102, 32), dtype=bool)
    assert _occupied_blocks(occupancy) == 0
    occupancy[0, 0, 0] = occupancy[3, 3, 3] = True
    occupancy[4, 0, 0] = occupancy[200, 101, 31] = True
    assert _occupied_blocks(occupancy) == 3
    occupancy[:] = True
    assert _occupied_blocks(occupancy) == 51 * 26 * 8


def test_sparse_label_capacity_uses_roi_origin_and_visibility(tmp_path):
    # The near window starts at (149, 149), which is not a multiple of four.
    rows = np.array(
        [
            (149, 149, 0, 11000),
            (152, 152, 3, 11000),
            (349, 250, 31, 4001),  # last near cell
            (350, 250, 31, 4001),  # outside near only
            (170, 180, 5, 7001),  # unobserved
            (180, 180, 5, 0),  # free
        ],
        dtype=np.uint16,
    )
    valid = np.ones(SHAPE, dtype=bool)
    valid[170, 180, 5] = False
    path = tmp_path / "frame.npz"
    np.savez(
        path,
        occupancy=rows,
        volume_size=SHAPE,
        voxel_size=0.2,
        voxel_origin=(-40, -40, -2),
        valid_mask=np.packbits(valid),
    )
    near, wide = frame_histograms(path)
    assert (near.sum(), near[0], near[1]) == (2, 1, 1)
    assert wide @ np.arange(1, 65) == 4
    assert best_coverage(near[None], 1) == pytest.approx(2 / 3)
    assert best_coverage(near[None], 2) == 1


def test_projection_visibility_and_all_invalid_queries():
    image = torch.arange(6 * 4, dtype=torch.float32).reshape(6, 1, 2, 2)
    projection = torch.eye(3, 4).repeat(6, 1, 1)
    # Exclude the last two cameras, despite their large attention logits.
    projection[4:, 0, 3] = 704
    points = torch.tensor(
        [
            [[176, 64, 1, 1], [528, 192, 1, 1]],  # two pixel centres in a 2x2 feature map
            [[352, 128, 1, 1], [704, 128, 1, 1]],  # midpoint and right edge
            [[0, 0, 0, 1], [176, 64, -1, 1]],
        ],
        dtype=torch.float32,
    )
    logits = torch.zeros(6, 3, 2)
    logits[4:] = 100
    pooled = ProjectAndSample()(image, projection, points, logits)
    torch.testing.assert_close(pooled[:, 0], torch.tensor([7.5, 7.5, 0.0]))

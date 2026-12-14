from math import log

import torch

from projects.bevformer_pillars.models.encoders import view_transform
from projects.bevformer_pillars.models.encoders.pillar import KeyframeHeightOffsets, KeyframeHeightPrior, PointToPillars
from projects.bevformer_pillars.tests.helpers import image_meta


def test_height_offsets_clamp_keyframe_returns_in_their_own_bands():
    bev_range = (0, 0, -2, 1.8, 1.2, 2)
    pack = PointToPillars((0.3, 0.3), bev_range, max_points_per_pillar=8, max_pillars=32)
    offsets = KeyframeHeightOffsets(bev_range, (3, 2), max_offset=0.3)
    points = torch.tensor([
        [0.7, 0.2, -1.9, 1, 0],
        [0.7, 0.2, -1.8, 1, 0],
        [0.7, 0.2, -1.01, 1, 0.1],
        [0.7, 0.2, 1.8, 1, 0.1],
        [1.3, 0.8, 0.7, 1, 0],
        [1.3, 0.8, 0.9, 1, 0],
        [0.2, 0.2, -0.9, 1, 0.1],
    ])
    second = torch.tensor([[0.7, 0.2, 1.9, 1, 0]])
    heights = torch.tensor([-1.5, -0.5, 0.5, 1.5])
    expected = torch.zeros(2, 6, 4)
    expected[0, 1, 0] = -0.3
    expected[0, 5, 2] = 0.3
    expected[1, 1, 3] = 0.3

    torch.testing.assert_close(offsets(*pack([points, second]), 2, heights), expected)
    repeated = torch.cat((points, points))
    torch.testing.assert_close(offsets(*pack([repeated, second]), 2, heights), expected)
    assert offsets(*pack([points[:0]]), 1, heights).count_nonzero() == 0


def test_height_offsets_change_projection_per_sample():
    refs = torch.tensor([[[0.0, 0.0, -0.5, 1.0], [0.0, 0.0, 0.5, 1.0]]])
    canvas = (20, 20)
    projection = [[1, 0, 4, 10], [0, 1, 4, 10], [0, 0, 0, 1]]
    metas = [image_meta([projection], *canvas), image_meta([projection], *canvas)]
    offsets = torch.tensor([[[0.3, 0.0]], [[0.0, -0.2]]])
    base_uv, _, base_extent = view_transform.project_reference_points(refs, metas, canvas)
    uv, visible, extent = view_transform.project_reference_points(refs, metas, canvas, height_offsets=offsets)
    torch.testing.assert_close(uv - base_uv, offsets[:, None, :, :, None].expand_as(uv) * 0.2)
    torch.testing.assert_close(extent, base_extent)
    assert visible.all()
    torch.testing.assert_close(refs[0, :, 2], torch.tensor([-0.5, 0.5]))


def test_height_prior_uses_keyframe_points_and_query_order():
    bev_range = (0, 0, -2, 1.8, 1.2, 2)
    pack = PointToPillars((0.3, 0.3), bev_range, max_points_per_pillar=8, max_pillars=32)
    prior = KeyframeHeightPrior(bev_range, (3, 2), weight=1.0)
    points = torch.tensor([
        [0.7, 0.2, -1.5, 1, 0],   # Keyframe at query (x=1, y=0).
        [0.7, 0.2, 1.5, 1, 0.1],  # Sweep in the same pillar.
        [1.3, 0.8, 0.0, 1, 0],    # Between the two middle reference heights.
        [0.2, 0.2, -0.5, 1, 0.1], # Sweep-only cell; padded slots also have lag zero.
    ])
    second = torch.tensor([[0.7, 0.2, 1.5, 1, 0]])
    heights = torch.tensor([-1.5, -0.5, 0.5, 1.5])
    expected = torch.zeros(2, 6, 4)
    expected[0, 1, 0] = log(2)
    expected[0, 5, 1:3] = log(1.5)
    expected[1, 1, 3] = log(2)

    torch.testing.assert_close(prior(*pack([points, second]), 2, heights), expected)
    repeated = torch.cat((points, points))
    torch.testing.assert_close(prior(*pack([repeated, second]), 2, heights), expected)
    assert prior(*pack([points[:0]]), 1, heights).count_nonzero() == 0


def test_height_prior_changes_weights_in_the_existing_sampler(monkeypatch):
    calls = []
    sample = view_transform.multi_scale_deformable_attn_pytorch

    def record(value, shapes, locations, weights):
        calls.append((locations.detach(), weights.detach()))
        return sample(value, shapes, locations, weights)

    monkeypatch.setattr(view_transform, "multi_scale_deformable_attn_pytorch", record)
    attention = view_transform.SpatialCrossAttention(8, heads=2, points=8, heights=4)
    with torch.no_grad():
        attention.offsets.bias.zero_()
        query = torch.zeros(1, 2, 8)
        image = torch.randn(1, 1, 8, 4, 4)
        uv = torch.full((1, 1, 2, 4, 2), 0.5)
        visible = torch.ones(1, 1, 2, 4, dtype=torch.bool)
        extent = torch.ones(1, 1, 2)
        baseline = attention(query, image, uv, visible, extent)
        bias = torch.zeros(1, 2, 4)
        bias[0, 0, 0] = log(2)
        guided = attention(query, image, uv, visible, extent, bias)

    assert len(calls) == 2
    torch.testing.assert_close(calls[0][0], calls[1][0], rtol=0, atol=0)
    baseline_weights, guided_weights = calls[0][1], calls[1][1]
    assert baseline_weights.shape == guided_weights.shape == (1, 2, 2, 1, 8)
    torch.testing.assert_close(guided_weights[0, 0, 0, 0], torch.tensor([0.2, 0.1, 0.1, 0.1] * 2))
    torch.testing.assert_close(guided_weights[:, 1], baseline_weights[:, 1], rtol=0, atol=0)
    torch.testing.assert_close(guided[:, 1], baseline[:, 1], rtol=0, atol=0)

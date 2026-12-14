# Copyright (c) OpenMMLab. All rights reserved.
from fractions import Fraction
from functools import lru_cache
from math import ceil

import numpy as np
import torch


def derive_bev_grid(point_cloud_range, bev_resolution, pillar_size):
    """Derive the BEV and pillar canvases from the valid metric range."""
    bounds = [Fraction(str(value)) for value in point_cloud_range]
    resolution = Fraction(str(bev_resolution))
    widths = [Fraction(str(value)) for value in pillar_size]
    spans = [upper - lower for lower, upper in zip(bounds[:3], bounds[3:])]
    if len(bounds) != 6 or len(widths) != 2 or min(resolution, *widths, *spans) <= 0:
        raise ValueError("Expected increasing XYZ bounds and positive grid pitches.")

    # The stride-2 SECOND stage needs an even number of cells on each axis.
    bev_shape = [2 * ceil(span / (2 * resolution)) for span in spans[:2]]
    bev_spans = [count * resolution for count in bev_shape]
    pillar_shape = [ceil(span / width) for span, width in zip(bev_spans, widths)]
    bev_upper = [float(lo + span) for lo, span in zip(bounds[:2], bev_spans)]
    pillar_upper = [float(lo + count * width) for lo, count, width in zip(bounds[:2], pillar_shape, widths)]
    lower = list(point_cloud_range[:3])
    zmax = point_cloud_range[5]
    height = float(spans[2])
    return dict(
        bev_shape=bev_shape,
        bev_grid_range=[*lower, *bev_upper, zmax],
        grid_size=[*pillar_shape, 1],
        pillar_grid_range=[*lower, *pillar_upper, zmax],
        voxel_size=[*pillar_size, height],
        bbox_voxel_size=[bev_resolution, bev_resolution, height],
    )


@lru_cache(maxsize=128)
def metric_axis(lower, count, *, upper=None, step=None, centers=False):
    """Build float64 grid positions from the configured decimal metres."""
    if count < 1 or (upper is None) == (step is None):
        raise ValueError("Provide a positive cell count and one of upper or step.")
    start = Fraction(str(lower))
    pitch = (
        (Fraction(str(upper)) - start) / int(count)
        if step is None
        else Fraction(str(step))
    )
    if pitch <= 0:
        raise ValueError("Grid cells must have positive width.")
    if centers:
        start += pitch / 2
    # Round each physical position once. For example -1 + 3 * 0.4 is the
    # 0.2 m edge, including when a float64 point is exactly on that edge.
    return np.fromiter(
        (float(start + i * pitch) for i in range(count + int(not centers))),
        dtype=np.float64,
    )


def cell_indices(coordinates, edges):
    """Index half-open cells along the final coordinate dimension."""
    if isinstance(coordinates, torch.Tensor):
        return torch.stack(
            [
                torch.searchsorted(
                    torch.as_tensor(axis, device=coordinates.device).contiguous(),
                    coordinates[..., i].double().contiguous(),
                    right=True,
                )
                - 1
                for i, axis in enumerate(edges)
            ],
            dim=-1,
        )
    return np.stack(
        [
            np.searchsorted(axis, coordinates[..., i], side="right") - 1
            for i, axis in enumerate(edges)
        ],
        axis=-1,
    )

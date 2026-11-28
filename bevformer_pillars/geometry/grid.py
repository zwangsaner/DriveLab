# Copyright (c) OpenMMLab. All rights reserved.
from fractions import Fraction
from functools import lru_cache

import numpy as np
import torch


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

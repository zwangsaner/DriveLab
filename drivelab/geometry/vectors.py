# Copyright (c) OpenMMLab. All rights reserved.
import numpy as np

MAP_CLASSES = ("divider", "ped_crossing", "boundary")


def resample_line(xy, count):
    """Interpolate along arc length, including both endpoints."""
    xy = np.asarray(xy, dtype=np.float64)
    lengths = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    xy = xy[np.r_[True, lengths > 0]]
    dist = np.r_[0.0, np.cumsum(lengths[lengths > 0])]
    steps = np.linspace(0.0, dist[-1], count)
    return np.stack([np.interp(steps, dist, col) for col in xy.T], axis=1).astype(np.float32)

# Copyright (c) OpenMMLab. All rights reserved.
import math

import numpy as np

from .grid import metric_axis


class OccupancyGrid:
    """XY prediction grid anchored at the lower edges of the augmented BEV."""

    def __init__(self, bev_grid_range, bev_shape, roi_xy, output_resolution=None, z_range=None):
        bounds = np.asarray(bev_grid_range, dtype=np.float64)
        shape = np.asarray(bev_shape, dtype=int)
        if (
            bounds.shape != (6,)
            or shape.shape != (2,)
            or np.any(shape <= 0)
            or not (np.isfinite(bounds).all() and (bounds[3:] > bounds[:3]).all())
        ):
            raise ValueError("Expected increasing XYZ bounds and a positive BEV shape.")
        roi = (
            bounds[[0, 1, 3, 4]]
            if roi_xy is None
            else np.asarray(roi_xy, dtype=np.float64)
        )
        if (
            roi.shape != (4,)
            or not np.isfinite(roi).all()
            or np.any(roi[2:] <= roi[:2])
        ):
            raise ValueError(
                "roi_xy must contain increasing finite (xmin, ymin, xmax, ymax)."
            )
        if output_resolution is not None and not (
            np.isfinite(output_resolution) and output_resolution > 0
        ):
            raise ValueError(
                "output_resolution must be a positive finite XY cell size in metres."
            )

        axes, window = [], []
        edges = bounds.copy()
        if z_range is not None:
            z_bounds = np.asarray(z_range, dtype=np.float64)
            if z_bounds.shape != (2,) or not np.isfinite(z_bounds).all() or z_bounds[0] >= z_bounds[1]:
                raise ValueError("z_range must contain increasing finite (zmin, zmax).")
            edges[[2, 5]] = z_bounds
        for i, n in enumerate(shape):
            lo, hi = bounds[i], bounds[i + 3]
            if output_resolution is None:
                centres = metric_axis(lo, n, upper=hi, centers=True)
                axis_edges = metric_axis(lo, n, upper=hi)
            else:
                n = math.ceil((hi - lo) / output_resolution)
                centres = metric_axis(lo, n, step=output_resolution, centers=True)
                # On a partial last cell the centre must still lie inside the shared BEV.
                centres = centres[: np.searchsorted(centres, hi)]
                axis_edges = metric_axis(lo, n, step=output_resolution)
            start, stop = np.searchsorted(centres, roi[[i, i + 2]])
            if start == stop:
                raise ValueError("The occupancy ROI contains no output cell centres.")
            axes.append(centres)
            window.append(slice(int(start), int(stop)))
            edges[[i, i + 3]] = axis_edges[[start, stop]]
        self.axes = tuple(axes)
        self.full_shape = tuple(map(len, axes))
        self.window = tuple(window)
        self.bounds = tuple(edges.round(12).tolist())


def occupancy_window(bev_grid_range, bev_shape, roi_xy):
    """Select shared BEV cell centres in [xmin, xmax) × [ymin, ymax)."""
    grid = OccupancyGrid(bev_grid_range, bev_shape, roi_xy)
    return grid.window, grid.bounds


def bev_interpolation_axes(bev_grid_range, bev_shape, target_axes, source_margin=0):
    """Locate the source crop with optional context and normalize the target centres."""
    source_xy, normalized = [], []
    for i, (size, centres) in enumerate(zip(bev_shape, target_axes)):
        lo, hi = bev_grid_range[i], bev_grid_range[i + 3]
        indices = (centres - lo) * (size / (hi - lo)) - 0.5
        # Extend the border cell to its physical edge.
        indices = indices.clip(0, size - 1)
        start = max(0, math.floor(indices[0]) - source_margin)
        stop = min(size, math.ceil(indices[-1]) + 1 + source_margin)
        source_xy.append(slice(start, stop))
        normalized.append(2 * (indices - start + 0.5) / (stop - start) - 1)
    return tuple(source_xy), normalized


def _integer_resize_factors(bev_grid_range, bev_shape, resolution):
    factors = []
    for i, n in enumerate(bev_shape):
        ratio = (bev_grid_range[i + 3] - bev_grid_range[i]) / (n * resolution)
        factor = round(ratio)
        if factor < 1 or not math.isclose(ratio, factor, rel_tol=0, abs_tol=1e-12):
            return None
        factors.append(factor)
    return tuple(factors)


def aligned_upsample_window(bev_grid_range, bev_shape, resolution, target_xy):
    """Find the whole coarse cells and resize scales for an aligned target window."""
    factors = _integer_resize_factors(bev_grid_range, bev_shape, resolution)
    if factors is None or any(s.start % k or s.stop % k for s, k in zip(target_xy, factors)):
        raise ValueError("Aligned ROI upsampling needs integer scales and ROI edges on shared BEV cell boundaries.")
    source_xy = tuple(slice(s.start // k, s.stop // k) for s, k in zip(target_xy, factors))
    return source_xy, factors[::-1]  # torch image layout is Y, X


def aligned_resize(bev_grid_range, bev_shape, resolution, source_xy, target_xy):
    """Return static Resize scales and fine slices for integer upsampling."""
    factors = _integer_resize_factors(bev_grid_range, bev_shape, resolution)
    if factors is None:
        return None
    # Both grids start at the same metric origin. Coarse edge i is fine edge i*k.
    trim_xy = tuple(
        slice(t.start - s.start * k, t.stop - s.start * k)
        for s, t, k in zip(source_xy, target_xy, factors)
    )
    return factors[::-1], trim_xy[::-1]  # torch image layout is Y, X


def crop_full_bev_labels(labels, full_shape, window):
    """Accept either an ROI or a full canvas at the output grid's resolution."""
    if tuple(labels.shape[:2]) == full_shape:
        return labels[window]
    return labels

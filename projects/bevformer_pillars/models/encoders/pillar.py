# Copyright (c) OpenMMLab. All rights reserved.
import numpy as np
import torch
from mmengine.registry import MODELS
from torch import nn
from torch.nn import functional as F

from mmdet3d.models.voxel_encoders import PillarFeatureNet

from ...geometry.grid import cell_indices, metric_axis
from .bev import BEVResidualBlock


@MODELS.register_module()
class PointToPillars(nn.Module):
    """Pack raw point features by XY column for pillar feature encoding."""

    def __init__(
        self,
        pillar_size,
        point_cloud_range,
        max_points_per_pillar,
        max_pillars,
        valid_range=None,
    ):
        super().__init__()
        self.pillar_size = tuple(pillar_size)
        self.point_cloud_range = tuple(point_cloud_range)
        self.valid_range = tuple(
            point_cloud_range if valid_range is None else valid_range
        )
        bounds = np.asarray(point_cloud_range)
        if (
            len(pillar_size) != 2
            or min(pillar_size) <= 0
            or bounds.shape != (6,)
            or np.any(bounds[3:] <= bounds[:3])
        ):
            raise ValueError("Expected positive XY pillar size and XYZ range.")
        cells = (bounds[3:5] - bounds[:2]) / pillar_size
        if not np.allclose(cells, np.rint(cells), rtol=0.0, atol=1e-4):
            raise ValueError("The XY range must contain whole pillars.")
        self.grid_shape = tuple(int(n) for n in np.rint(cells))
        self.edges = tuple(
            metric_axis(bounds[i], n, step=pillar_size[i])
            for i, n in enumerate(self.grid_shape)
        )
        valid = np.asarray(self.valid_range)
        if (
            valid.shape != (6,)
            or np.any(valid[:3] < bounds[:3])
            or np.any(valid[3:] > bounds[3:])
            or np.any(valid[3:] <= valid[:3])
        ):
            raise ValueError("Physical ROI must lie inside the pillar grid.")
        self.max_points_per_pillar = max_points_per_pillar
        if isinstance(max_pillars, int):
            max_pillars = (max_pillars, max_pillars)
        self.max_pillars = tuple(max_pillars)
        if (
            max_points_per_pillar < 1
            or len(self.max_pillars) != 2
            or min(self.max_pillars) < 1
        ):
            raise ValueError("Expected positive point and train/test limits.")

    def _pack_sample(self, points, batch_index, edges, bounds, limit):
        xyz = points[:, :3]
        inside = ((xyz >= bounds[:3]) & (xyz < bounds[3:])).all(dim=1)
        points = points[inside]
        xy = cell_indices(points[:, :2], edges)
        nx, ny = self.grid_shape
        cell = xy[:, 1].clamp(0, ny - 1) * nx + xy[:, 0].clamp(0, nx - 1)
        order = cell.argsort(stable=True)
        cells, counts = torch.unique_consecutive(cell[order], return_counts=True)
        starts = counts.cumsum(0) - counts
        # Apply the per-scan cap in input order, independent of XY location.
        selected = order[starts].argsort()[:limit]
        cells = cells[selected]
        counts = counts[selected].clamp_max(self.max_points_per_pillar)
        slots = torch.arange(self.max_points_per_pillar, device=points.device)
        keep = slots < counts[:, None]
        source = (starts[selected, None] + slots)[keep]
        features = points.new_zeros(
            (cells.numel(), self.max_points_per_pillar, points.size(1))
        )
        features[keep] = points[order[source]]

        # The pillar encoder and scatter use a constant z index.
        coors = torch.stack(
            (
                torch.full_like(cells, batch_index),
                torch.zeros_like(cells),
                cells // nx,
                cells % nx,
            ),
            dim=1,
        )
        return features, counts.int(), coors.int()

    @torch.no_grad()
    def forward(self, points):
        """Return point features, counts and (batch, 0, y, x) coordinates."""
        bounds = points[0].new_tensor(self.valid_range, dtype=torch.float64)
        edges = tuple(
            torch.as_tensor(axis, device=bounds.device) for axis in self.edges
        )
        limit = self.max_pillars[0 if self.training else 1]
        samples = [
            self._pack_sample(p.float(), i, edges, bounds, limit)
            for i, p in enumerate(points)
        ]
        if len(samples) == 1:
            return samples[0]
        return tuple(torch.cat(parts) for parts in zip(*samples))


@MODELS.register_module()
class MaskedPillarFeatureNet(PillarFeatureNet):
    """Normalize and pool valid points using the CenterPoint PFN parameters."""

    def forward(self, features, num_points, coors, *args, **kwargs):
        lengths = num_points.long().clamp(0, features.shape[1])
        slots = torch.arange(features.shape[1], device=features.device)
        pillar, slot = (slots < lengths[:, None]).nonzero(as_tuple=True)
        points = features[pillar, slot]
        xyz = points[:, :3]
        decorations = []
        # The packed points are in pillar order with exactly `lengths` points per pillar.
        if self._with_cluster_center:
            mean = torch.segment_reduce(xyz, "mean", lengths=lengths, initial=0, unsafe=True)
            decorations.append(xyz - mean[pillar])
        if self._with_voxel_center:
            size = xyz.new_tensor((self.vx, self.vy, self.vz))
            origin = xyz.new_tensor((self.x_offset, self.y_offset, self.z_offset))
            center = coors[:, (3, 2, 1)].to(xyz) * size + origin
            offset = xyz - center[pillar]
            decorations.append(offset)
            if self.legacy:
                xyz = offset
                points = torch.cat((xyz, points[:, 3:]), dim=1)
        if self._with_distance:
            decorations.append(xyz.norm(dim=1, keepdim=True))
        points = torch.cat((points, *decorations), dim=1)

        for layer in self.pfn_layers:
            encoded = layer.linear(points)
            norm = layer.norm
            if isinstance(norm, nn.BatchNorm1d) and norm.training and len(encoded) < 2:
                # Local BN needs two points to estimate variance. SyncBN collects across ranks.
                encoded = F.batch_norm(
                    encoded, norm.running_mean, norm.running_var, norm.weight, norm.bias, eps=norm.eps
                )
            else:
                encoded = norm(encoded.unsqueeze(-1)).squeeze(-1)
            encoded = encoded.relu()
            reduction = "max" if layer.mode == "max" else "mean"
            pooled = torch.segment_reduce(encoded, reduction, lengths=lengths, initial=0, unsafe=True)
            if layer.last_vfe:
                return pooled
            points = torch.cat((encoded, pooled[pillar]), dim=1)


@MODELS.register_module()
class PillarBEVEncoder(BEVResidualBlock):
    """Keep the LiDAR-only encoder name used by earlier configurations."""


class _KeyframePointGrid(nn.Module):
    def __init__(self, bev_range, bev_shape):
        super().__init__()
        self.bev_shape = tuple(bev_shape)
        self.z_min, self.z_max = bev_range[2], bev_range[5]
        self.register_buffer(
            "x_edges", torch.from_numpy(metric_axis(bev_range[0], bev_shape[0], upper=bev_range[3])),
            persistent=False,
        )
        self.register_buffer(
            "y_edges", torch.from_numpy(metric_axis(bev_range[1], bev_shape[1], upper=bev_range[4])),
            persistent=False,
        )

    def _keyframe_heights(self, features, counts, coords):
        if features.shape[-1] < 5:
            raise ValueError("LiDAR height guidance requires the point time lag in channel 4.")
        slots = torch.arange(features.shape[1], device=features.device)
        keyframe = (slots < counts[:, None]) & (features[..., 4] == 0)
        pillar, slot = keyframe.nonzero(as_tuple=True)
        xyz = features[pillar, slot, :3].float()
        x, y = cell_indices(xyz[:, :2], (self.x_edges, self.y_edges)).unbind(-1)
        nx, ny = self.bev_shape
        z = xyz[:, 2]
        valid = (x >= 0) & (x < nx) & (y >= 0) & (y < ny) & (z >= self.z_min) & (z < self.z_max)
        cells = (coords[pillar, 0].long() * ny + y.clamp(0, ny - 1)) * nx + x.clamp(0, nx - 1)
        return cells, z, valid


class KeyframeHeightPrior(_KeyframePointGrid):
    """Build a logit bias for each camera BEV query and reference height."""

    def __init__(self, bev_range, bev_shape, weight):
        super().__init__(bev_range, bev_shape)
        self.weight = weight

    @torch.no_grad()
    def forward(self, features, counts, coords, batch_size, reference_heights):
        cells, z, valid = self._keyframe_heights(features, counts, coords)
        nx, ny = self.bev_shape
        heights = reference_heights.float()
        pitch = (self.z_max - self.z_min) / heights.numel()
        support = (1 - (z[:, None] - heights).abs() / pitch).clamp_min_(0)
        support.masked_fill_(~valid[:, None], 0)

        # Max support preserves the evidence if missing sweeps repeat keyframe points.
        evidence = support.new_zeros((batch_size * ny * nx, heights.numel()))
        evidence.scatter_reduce_(0, cells[:, None].expand_as(support), support, reduce="amax")
        evidence = evidence.reshape(batch_size, ny * nx, heights.numel())
        evidence = evidence / evidence.sum(dim=-1, keepdim=True).clamp_min(1)
        return torch.log1p(self.weight * evidence)


class KeyframeHeightOffsets(_KeyframePointGrid):
    """Move each reference height toward the return midpoint in its height band."""

    def __init__(self, bev_range, bev_shape, max_offset):
        super().__init__(bev_range, bev_shape)
        self.max_offset = max_offset

    @torch.no_grad()
    def forward(self, features, counts, coords, batch_size, reference_heights):
        cells, z, valid = self._keyframe_heights(features, counts, coords)
        nx, ny = self.bev_shape
        heights = reference_heights.float()
        num_heights = heights.numel()
        pitch = (self.z_max - self.z_min) / num_heights
        band = ((z - self.z_min) / pitch).floor().long().clamp_(0, num_heights - 1)
        indices = cells * num_heights + band
        size = batch_size * ny * nx * num_heights
        # Interval endpoints are invariant to padding that repeats keyframe returns.
        low = z.new_full((size,), float("inf"))
        high = z.new_full((size,), -float("inf"))
        low.scatter_reduce_(0, indices, z.masked_fill(~valid, float("inf")), reduce="amin")
        high.scatter_reduce_(0, indices, z.masked_fill(~valid, -float("inf")), reduce="amax")
        low = low.reshape(batch_size, ny * nx, num_heights)
        high = high.reshape_as(low)
        observed = low <= high
        midpoint = torch.where(observed, (low + high) * 0.5, heights)
        limit = min(self.max_offset, 0.5 * pitch)
        return (midpoint - heights).clamp_(-limit, limit)


class PillarAreaPool(nn.Module):
    """Average pillar features over the metric footprint of each BEV cell.

    The grids share their lower XY corner. Space outside the valid LiDAR
    range contributes zero, including the partial final BEV row.
    """

    def __init__(self, pillar_size, pillar_shape, bev_range, bev_shape, valid_range):
        super().__init__()
        for axis, name in enumerate(("x", "y")):
            origin = bev_range[axis]
            cell = (bev_range[axis + 3] - origin) / bev_shape[axis]
            width = pillar_size[axis]
            # Relative metric coordinates avoid a translation-dependent
            # rounding error when edges coincide at the common grid origin.
            edges = torch.arange(bev_shape[axis] + 1, dtype=torch.float64)
            edges = edges * cell
            first = torch.floor(edges[:-1] / width).long()
            taps = int(np.ceil(cell / width)) + 1
            indices = first[:, None] + torch.arange(taps)
            left = indices.double() * width
            lo = torch.maximum(left, edges[:-1, None]).clamp_min(
                valid_range[axis] - origin
            )
            hi = torch.minimum(left + width, edges[1:, None]).clamp_max(
                valid_range[axis + 3] - origin
            )
            weights = (hi - lo).clamp_min(0) / cell
            weights[indices >= pillar_shape[axis]] = 0
            self.register_buffer(
                name + "_indices",
                indices.clamp_max(pillar_shape[axis] - 1),
                persistent=False,
            )
            self.register_buffer(name + "_weights", weights.float(), persistent=False)

    @staticmethod
    def _pool_axis(features, indices, weights):
        samples = features.index_select(-1, indices.flatten())
        samples = samples.unflatten(-1, indices.shape)
        return (samples * weights.to(features.dtype)).sum(dim=-1)

    def forward(self, pillar_yx):
        features = self._pool_axis(pillar_yx, self.x_indices, self.x_weights)
        features = self._pool_axis(
            features.transpose(-2, -1), self.y_indices, self.y_weights
        )
        return features.transpose(-2, -1).contiguous()


def build_pillar_projection(
    pillar_layer, scatter, pfn_cfg, *, bev_range, bev_shape, out_channels
):
    """Build the spatial resampler and channel projection for the camera BEV grid."""
    nx, ny = bev_shape
    bounds = np.asarray(bev_range)
    pillar_bounds = np.asarray(pillar_layer.point_cloud_range)
    valid_bounds = np.asarray(pillar_layer.valid_range)
    scatter_xy = (scatter.nx, scatter.ny)
    pillar_dims = (*pillar_layer.pillar_size, pillar_bounds[5] - pillar_bounds[2])
    if (
        min(nx, ny) < 1
        or scatter_xy != pillar_layer.grid_shape
        or not np.allclose(
            pillar_bounds[[0, 1, 2, 5]], bounds[[0, 1, 2, 5]], rtol=0.0, atol=1e-6
        )
        or np.any(valid_bounds[3:5] > bounds[3:5] + 1e-6)
        or not np.allclose(pillar_bounds, pfn_cfg["point_cloud_range"])
        or not np.allclose(pfn_cfg["voxel_size"], pillar_dims)
    ):
        raise ValueError(
            "Camera and pillar grids must share their origin "
            "and height, cover the valid ROI, and match the "
            "PFN and scatter geometry."
        )

    stride = scatter_xy[0] // nx
    if scatter_xy == (stride * nx, stride * ny) and np.allclose(
        pillar_bounds, bounds, rtol=0.0, atol=1e-6
    ):
        # A strided convolution groups exactly the pillars in each BEV cell.
        resampler = nn.Identity()
    else:
        resampler = PillarAreaPool(
            pillar_layer.pillar_size, scatter_xy, bounds, (nx, ny), valid_bounds
        )
        stride = 1  # The area pool already resampled the spatial dimensions.
    projection = nn.Sequential(
        nn.Conv2d(
            scatter.in_channels,
            out_channels,
            kernel_size=stride,
            stride=stride,
            bias=False,
        ),
        nn.BatchNorm2d(out_channels, eps=1e-3, momentum=0.01),
        nn.ReLU(inplace=True),
    )
    return resampler, projection

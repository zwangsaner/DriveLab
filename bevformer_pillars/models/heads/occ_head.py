# Copyright (c) OpenMMLab. All rights reserved.
"""FlashOCC BEVOCCHead2D for shared BEV tensors in [B, C, X, Y] order."""

import numpy as np
import torch
from mmdet.utils import reduce_mean
from torch import nn
from torch.nn import functional as F

from mmdet3d.registry import MODELS

from ...geometry.occ_grid import (
    OccupancyGrid,
    aligned_resize,
    bev_interpolation_axes,
    crop_full_bev_labels,
)


@MODELS.register_module()
class FlashOCCHead2D(nn.Module):
    """Predict height bins and semantic classes from a 2D BEV feature map."""

    def __init__(
        self,
        in_channels=512,
        hidden_channels=256,
        num_z=16,
        num_classes=18,
        loss_weight=1.0,
        roi_xy=None,
        bev_grid_range=None,
        bev_shape=None,
        output_resolution=None,
        z_range=None,
    ):
        super().__init__()
        self.num_z = num_z
        self.num_classes = num_classes
        self.loss_weight = loss_weight
        self.bev_shape = tuple(bev_shape) if bev_shape is not None else None
        self.full_occ_shape = self.bev_shape
        self.output_grid_range = None
        self.output_xy = self.input_xy = self.inner_xy = (slice(None), slice(None))
        self.resize = None
        self.register_buffer("sampling_grid", None, persistent=False)
        if self.bev_shape is not None and bev_grid_range is not None:
            grid = OccupancyGrid(
                bev_grid_range, self.bev_shape, roi_xy, output_resolution, z_range
            )
            self.full_occ_shape = grid.full_shape
            self.output_xy, self.output_grid_range = grid.window, grid.bounds
            # Compute the 3x3 convolution with one output cell of context.
            context = tuple(
                slice(max(0, s.start - 1), min(n, s.stop + 1))
                for s, n in zip(grid.window, grid.full_shape)
            )
            self.inner_xy = tuple(
                slice(s.start - outer.start, s.stop - outer.start)
                for s, outer in zip(grid.window, context)
            )
            self.input_xy = context
            if output_resolution is not None:
                target_axes = [axis[s] for axis, s in zip(grid.axes, context)]
                self.input_xy, normalized_xy = bev_interpolation_axes(
                    bev_grid_range, self.bev_shape, target_axes
                )
                self.resize = aligned_resize(
                    bev_grid_range,
                    self.bev_shape,
                    output_resolution,
                    self.input_xy,
                    context,
                )
                if self.resize is None:
                    grid = np.stack(np.meshgrid(*normalized_xy, indexing="xy"), axis=-1)
                    self.sampling_grid = torch.from_numpy(grid.astype(np.float32))
        elif roi_xy is not None or output_resolution is not None or z_range is not None:
            raise ValueError(
                "Configuring the FlashOCC output grid needs the shared bev_grid_range and bev_shape."
            )
        self.final_conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 3, padding=1), nn.ReLU(inplace=True)
        )
        self.predictor = nn.Sequential(
            nn.Linear(hidden_channels, 2 * hidden_channels),
            nn.Softplus(),
            nn.Linear(2 * hidden_channels, num_z * num_classes),
        )

    def forward(self, bev_xy):
        if self.bev_shape is not None and bev_xy.shape[-2:] != self.bev_shape:
            raise ValueError(
                f"Expected shared BEV {self.bev_shape}, got {bev_xy.shape[-2:]}."
            )
        xs, ys = self.input_xy
        bev_yx = bev_xy[:, :, xs, ys].transpose(2, 3)
        if self.resize is not None:
            scale_yx, (ys, xs) = self.resize
            bev_yx = F.interpolate(
                bev_yx, scale_factor=scale_yx, mode="bilinear", align_corners=False
            )[:, :, ys, xs]
        elif self.sampling_grid is not None:
            # Pixel centres and bilinear weights need float32 under AMP.
            dtype = torch.float64 if bev_yx.dtype == torch.float64 else torch.float32
            bev_yx = F.grid_sample(
                bev_yx.to(dtype),
                self.sampling_grid.to(dtype).expand(bev_yx.shape[0], -1, -1, -1),
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            ).to(bev_xy.dtype)
        # FlashOCC's 2D kernel operates on [Y, X]; labels are stored as [X, Y, Z].
        features = self.final_conv(bev_yx).permute(0, 3, 2, 1)
        xs, ys = self.inner_xy
        return self.predictor(features[:, xs, ys]).unflatten(
            -1, (self.num_z, self.num_classes)
        )

    def loss(self, bev_xy, samples):
        logits = self(bev_xy)
        labels = torch.stack(
            [
                crop_full_bev_labels(
                    s.gt_occ_semantics, self.full_occ_shape, self.output_xy
                )
                for s in samples
            ]
        ).long()
        if logits.shape[:-1] != labels.shape:
            raise ValueError(
                f"Occupancy grid {logits.shape[:-1]} differs from labels {labels.shape}."
            )
        loss = F.cross_entropy(
            logits.flatten(0, -2).float(),
            labels.flatten(),
            ignore_index=255,
            reduction="sum",
        )
        # DDP averages gradients. Divide each local sum by the mean valid
        # count so every supervised voxel in the global batch has equal weight.
        count = reduce_mean((labels != 255).sum().float())
        return {
            "occ.loss_ce": self.loss_weight * loss / count.masked_fill(count == 0, 1)
        }

    def predict(self, bev_xy):
        return self(bev_xy).argmax(-1).to(torch.uint8)

# Copyright (c) OpenMMLab. All rights reserved.
"""FlashOCC BEVOCCHead2D for shared BEV tensors in [B, C, X, Y] order."""

import numpy as np
import torch
from mmdet.utils import reduce_mean
from mmengine.model import BaseModule
from mmengine.registry import MODELS
from torch import nn
from torch.nn import functional as F

from mmdet3d.models.losses.lovasz_loss import lovasz_grad

from ...geometry.occ_grid import (
    OccupancyGrid,
    aligned_resize,
    aligned_upsample_window,
    bev_interpolation_axes,
    crop_full_bev_labels,
)


def _conv_window(window, shape):
    """Include one neighbour per side where the feature map has context."""
    context = tuple(slice(max(0, s.start - 1), min(n, s.stop + 1)) for s, n in zip(window, shape))
    margins = tuple((s.start - outer.start, outer.stop - s.stop) for s, outer in zip(window, context))
    return context, margins


def _foreground_lovasz_loss(log_probs, labels, free_class):
    """Approximate foreground mIoU over the valid voxels in this batch."""
    losses = []
    for label in labels.unique().tolist():
        if label == free_class:
            continue
        foreground = labels == label
        scores = log_probs[:, label].exp()
        errors = torch.where(foreground, 1.0 - scores, scores)
        errors, order = errors.sort(descending=True)
        foreground = foreground[order].to(log_probs.dtype)
        losses.append(errors.dot(lovasz_grad(foreground)))
    return torch.stack(losses).mean() if losses else log_probs.flatten()[:0].sum()


@MODELS.register_module()
class FlashOCCHead2D(BaseModule):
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
        predictor_rms=None,
        class_weights=None,
        lovasz_weight=0.0,
        free_class=None,
        conv_before_resize=False,
        upsample_aligned_roi=False,
        coarse_geometry_weight=0.0,
        init_cfg=None,
    ):
        super().__init__(init_cfg=init_cfg)
        if predictor_rms is not None and not 0 < predictor_rms < float("inf"):
            raise ValueError("predictor_rms must be finite and positive.")
        if not 0 <= lovasz_weight < float("inf"):
            raise ValueError("lovasz_weight must be finite and nonnegative.")
        if not 0 <= coarse_geometry_weight < float("inf"):
            raise ValueError("coarse_geometry_weight must be finite and nonnegative.")
        if coarse_geometry_weight and not upsample_aligned_roi:
            raise ValueError("Coarse geometry supervision requires upsample_aligned_roi=True.")
        free_class = num_classes - 1 if free_class is None else free_class
        if not 0 <= free_class < num_classes:
            raise ValueError("free_class must be a valid semantic class index.")
        if class_weights is not None:
            class_weights = torch.as_tensor(class_weights, dtype=torch.float32)
            if class_weights.shape != (num_classes,) or not (
                torch.isfinite(class_weights) & (class_weights > 0)
            ).all():
                raise ValueError("class_weights must contain one positive finite weight per class.")
        self.num_z = num_z
        self.num_classes = num_classes
        self.loss_weight = loss_weight
        self.lovasz_weight = lovasz_weight
        self.coarse_geometry_weight = coarse_geometry_weight
        self.free_class = free_class
        self.predictor_rms = predictor_rms
        self.bev_shape = tuple(bev_shape) if bev_shape is not None else None
        self.full_occ_shape = self.bev_shape
        self.output_grid_range = None
        self.output_xy = self.input_xy = (slice(None), slice(None))
        self.inner_xy = None
        self.resize = None
        self.input_padding = None
        if upsample_aligned_roi and output_resolution is None:
            raise ValueError("Aligned ROI upsampling requires output_resolution.")
        self.conv_before_resize = (conv_before_resize or upsample_aligned_roi) and output_resolution is not None
        conv_padding = (1, 1)
        self.register_buffer("class_weights", class_weights, persistent=False)
        self.register_buffer("sampling_grid", None, persistent=False)
        if self.bev_shape is not None and bev_grid_range is not None:
            grid = OccupancyGrid(
                bev_grid_range, self.bev_shape, roi_xy, output_resolution, z_range
            )
            self.full_occ_shape = grid.full_shape
            self.output_xy, self.output_grid_range = grid.window, grid.bounds
            if upsample_aligned_roi:
                coarse_xy, scale_yx = aligned_upsample_window(
                    bev_grid_range, self.bev_shape, output_resolution, grid.window
                )
                self.input_xy, margins_xy = _conv_window(coarse_xy, self.bev_shape)
                # Supply missing context at the shared BEV boundary before the valid convolution.
                padding = tuple(1 - margin for margins in margins_xy for margin in margins)
                if any(padding):
                    self.input_padding = padding  # x left/right, then y top/bottom
                conv_padding = (0, 0)
                self.resize = scale_yx, None
            elif self.conv_before_resize:
                self.input_xy = grid.window
            else:
                # The legacy order needs a convolution halo on the output grid.
                self.input_xy, margins_xy = _conv_window(grid.window, grid.full_shape)
                if all(before == after for before, after in margins_xy):
                    conv_padding = tuple(1 - before for before, _ in reversed(margins_xy))
                else:
                    self.inner_xy = tuple(
                        slice(s.start - outer.start, s.stop - outer.start)
                        for s, outer in zip(grid.window, self.input_xy)
                    )
            if output_resolution is not None and not upsample_aligned_roi:
                context = self.input_xy
                target_axes = [axis[s] for axis, s in zip(grid.axes, context)]
                # Keep the coarse neighbours needed by convolution at the sampled cells.
                self.input_xy, normalized_xy = bev_interpolation_axes(
                    bev_grid_range, self.bev_shape, target_axes, source_margin=int(self.conv_before_resize)
                )
                if not self.conv_before_resize:
                    self.resize = aligned_resize(
                        bev_grid_range, self.bev_shape, output_resolution, self.input_xy, context
                    )
                if self.resize is None:
                    grid = np.stack(np.meshgrid(*normalized_xy, indexing="xy"), axis=-1)
                    self.sampling_grid = torch.from_numpy(grid.astype(np.float32))
        elif roi_xy is not None or output_resolution is not None or z_range is not None:
            raise ValueError(
                "Configuring the FlashOCC output grid needs the shared bev_grid_range and bev_shape."
            )
        self.final_conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 3, padding=conv_padding),
            nn.ReLU(inplace=True),
        )
        self.predictor = nn.Sequential(
            nn.Linear(hidden_channels, 2 * hidden_channels),
            nn.Softplus(),
            nn.Linear(2 * hidden_channels, num_z * num_classes),
        )
        self.coarse_geometry = (
            nn.Conv2d(hidden_channels, num_z, 1) if coarse_geometry_weight else None
        )

    def _resample(self, bev_yx):
        if self.resize is not None:
            scale_yx, trim_yx = self.resize
            resized = F.interpolate(
                bev_yx, scale_factor=scale_yx, mode="bilinear", align_corners=False
            )
            if trim_yx is not None:
                ys, xs = trim_yx
                resized = resized[:, :, ys, xs]
            return resized
        if self.sampling_grid is not None:
            # Pixel centres and bilinear weights need float32 under AMP.
            dtype = torch.float64 if bev_yx.dtype == torch.float64 else torch.float32
            return F.grid_sample(
                bev_yx.to(dtype),
                self.sampling_grid.to(dtype).expand(bev_yx.shape[0], -1, -1, -1),
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            ).to(bev_yx.dtype)
        return bev_yx

    def _encode(self, bev_xy):
        if self.bev_shape is not None and bev_xy.shape[-2:] != self.bev_shape:
            raise ValueError(
                f"Expected BEV {self.bev_shape}, got {bev_xy.shape[-2:]}."
            )
        xs, ys = self.input_xy
        bev_yx = bev_xy[:, :, xs, ys].transpose(2, 3)
        if self.input_padding is not None:
            bev_yx = F.pad(bev_yx, self.input_padding)
        if not self.conv_before_resize:
            bev_yx = self._resample(bev_yx)
        return self.final_conv(bev_yx)

    def _decode(self, features):
        if self.conv_before_resize:
            features = self._resample(features)
        # FlashOCC's 2D kernel operates on [Y, X]; labels are stored as [X, Y, Z].
        features = features.permute(0, 3, 2, 1)
        if self.inner_xy is not None:
            xs, ys = self.inner_xy
            features = features[:, xs, ys]
        if self.predictor_rms is None:
            logits = self.predictor(features)
        else:
            hidden = self.predictor[1](self.predictor[0](features))
            # Keep the existing classifier weights and checkpoint keys.
            hidden = F.rms_norm(hidden, (hidden.shape[-1],), eps=1e-6)
            logits = self.predictor[2](hidden * self.predictor_rms)
        return logits.unflatten(-1, (self.num_z, self.num_classes))

    def forward(self, bev_xy):
        return self._decode(self._encode(bev_xy))

    def _coarse_geometry_loss(self, logits_yx, labels):
        logits = logits_yx.permute(0, 3, 2, 1).float()
        batch, nx, ny, nz = logits.shape
        (scale_y, scale_x), _ = self.resize
        fine = labels.reshape(batch, nx, scale_x, ny, scale_y, nz)
        valid = fine != 255
        valid_count = valid.sum(dim=(2, 4))
        occupied_count = ((fine != self.free_class) & valid).sum(dim=(2, 4))
        target = occupied_count.float() / valid_count.clamp_min(1)
        known = valid_count > 0
        loss = F.binary_cross_entropy_with_logits(logits, target, weight=known, reduction="sum")
        count = reduce_mean(known.sum().float())
        return self.loss_weight * self.coarse_geometry_weight * loss / count.masked_fill(count == 0, 1)

    def loss(self, bev_xy, samples):
        geometry_logits = None
        if self.training and self.coarse_geometry is not None:
            features = self._encode(bev_xy)
            logits = self._decode(features)
            geometry_logits = self.coarse_geometry(features)
        else:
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
        losses = {}
        if geometry_logits is not None:
            losses["occ.loss_coarse_geometry"] = self._coarse_geometry_loss(geometry_logits, labels)
        labels = labels.flatten()
        weights = self.class_weights
        if weights is not None:
            weights = weights.float()
        logits = logits.flatten(0, -2).float()
        valid = labels != 255
        valid_labels = labels[valid] if self.lovasz_weight or weights is not None else None
        # A separate sum lets CUDA evaluate the NLL and its gradient across many blocks.
        if self.lovasz_weight:
            log_probs = logits[valid].log_softmax(dim=-1)
            loss = F.nll_loss(log_probs, valid_labels, weight=weights, ignore_index=255, reduction="none").sum()
        else:
            loss = F.cross_entropy(logits, labels, weight=weights, ignore_index=255, reduction="none").sum()
        # DDP averages gradients. Use the mean weight across ranks so the
        # distributed loss matches a weighted mean over the global batch.
        count = valid.sum().float() if weights is None else weights[valid_labels].sum()
        count = reduce_mean(count)
        losses["occ.loss_ce"] = self.loss_weight * loss / count.masked_fill(count == 0, 1)
        if self.lovasz_weight:
            lovasz = _foreground_lovasz_loss(log_probs, valid_labels, self.free_class)
            losses["occ.loss_lovasz"] = self.loss_weight * self.lovasz_weight * lovasz
        return losses

    def predict(self, bev_xy):
        return self(bev_xy).argmax(-1).to(torch.uint8)

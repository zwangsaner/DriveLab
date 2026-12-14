# Copyright (c) OpenMMLab. All rights reserved.
import math

import torch
import torch.nn.functional as F
from mmdet.models.losses import FocalLoss
from mmdet.utils import reduce_mean
from mmengine.model import BaseModule
from mmengine.registry import MODELS
from torch import nn

from ..encoders.view_transform import augmented_camera_projection


@MODELS.register_module()
class Perspective3DHead(BaseModule):
    """Supervise monocular 3D centres directly on the multi-camera image features."""

    def __init__(self, in_channels, num_classes, hidden_channels=128, num_proposals=50, *, init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        if num_proposals < 0:
            raise ValueError("num_proposals must be nonnegative.")
        self.num_classes = num_classes
        self.num_proposals = num_proposals
        self.center_radius = 1.5  # feature cells
        self.depth_scale = 20.0  # metres
        self.tower = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 3, padding=1, bias=False),
            nn.GroupNorm(1, hidden_channels),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Conv2d(hidden_channels, num_classes, 1)
        # Projected XY offset, log-depth, log-size and projected heading (2D unit vector).
        self.box_regression = nn.Conv2d(hidden_channels, 8, 1)
        self.centerness = nn.Conv2d(hidden_channels, 1, 1)
        nn.init.constant_(self.classifier.bias, math.log(0.01 / 0.99))
        nn.init.normal_(self.box_regression.weight, std=0.001)
        nn.init.zeros_(self.box_regression.bias)
        self.loss_cls = FocalLoss(gamma=2.0, alpha=0.25)

    def forward(self, features, metas, canvas_shape, bounds, proposal_limit, samples=None, *, camera_projection=None):
        batch, views, _, height, width = features.shape
        hidden = self.tower(features.flatten(0, 1))
        logits = self.classifier(hidden).float()
        regression = self.box_regression(hidden).float().flatten(2).transpose(1, 2).unflatten(0, (batch, views))
        quality = self.centerness(hidden).float().reshape(batch, views, -1)
        # Keep calibration, back-projection and losses in FP32 under AMP.
        with torch.autocast(features.device.type, enabled=False):
            if camera_projection is None:
                camera_projection = augmented_camera_projection(metas, features.device)
            projection, view_sizes = camera_projection
            stride = projection.new_tensor([canvas_shape[1] / width, canvas_shape[0] / height])
            y, x = torch.meshgrid(
                torch.arange(height, device=features.device),
                torch.arange(width, device=features.device),
                indexing="ij",
            )
            cells = torch.stack((x, y), dim=-1).reshape(-1, 2) + 0.5
            valid_cells = (cells * stride < view_sizes[..., None, :]).all(-1)
            proposals = self._proposals(
                logits,
                regression,
                quality,
                projection,
                view_sizes,
                cells,
                stride,
                valid_cells,
                bounds,
                min(self.num_proposals, proposal_limit),
            )
            losses = {}
            if samples is not None:
                losses = self._loss(
                    logits,
                    regression,
                    quality,
                    projection,
                    view_sizes,
                    cells,
                    stride,
                    valid_cells,
                    samples,
                )
        return proposals, losses

    @torch.no_grad()
    def _proposals(
        self,
        logits,
        regression,
        quality,
        projection,
        view_sizes,
        cells,
        stride,
        valid_cells,
        bounds,
        limit,
    ):
        pixels = (cells + regression[..., :2]) * stride
        depth = self.depth_scale * regression[..., 2:3].clamp(-10, 8).exp()
        camera = torch.cat((pixels * depth, depth), dim=-1)
        xyz, status = torch.linalg.solve_ex(
            projection[..., :3].transpose(-1, -2),
            camera - projection[..., 3].unsqueeze(-2),
            left=False,
        )
        bounds = xyz.new_tensor(bounds)
        valid = (
            valid_cells
            & (status == 0)[..., None]
            & ((pixels >= 0) & (pixels < view_sizes[..., None, :])).all(-1)
            & ((xyz >= bounds[:3]) & (xyz < bounds[3:])).all(-1)
        )
        scores = logits.sigmoid() * quality.reshape(-1, 1, *logits.shape[-2:]).sigmoid()
        scores = scores.masked_fill(~valid.reshape(-1, 1, *logits.shape[-2:]), 0)
        scores = scores.masked_fill(scores != F.max_pool2d(scores, 3, stride=1, padding=1), 0)
        scores, labels = scores.max(1)
        scores = scores.reshape(len(xyz), -1)
        scores, indices = scores.topk(min(limit, scores.shape[-1]), dim=-1)
        labels = labels.reshape(len(xyz), -1).gather(1, indices)
        xy = xyz[..., :2].flatten(1, 2).gather(1, indices[..., None].expand(-1, -1, 2))
        return xy, labels, scores

    def _loss(self, logits, regression, quality, projection, view_sizes, cells, stride, valid_cells, samples):
        targets = [
            self._targets(sample, proj, sizes, cells, stride, valid)
            for sample, proj, sizes, valid in zip(samples, projection, view_sizes, valid_cells, strict=True)
        ]
        labels, boxes, centerness = map(torch.stack, zip(*targets))
        positive = labels < self.num_classes
        normalizer = reduce_mean(positive.sum().to(logits.dtype)).clamp_min(1.0)
        return dict(
            loss_perspective_cls=self.loss_cls(
                logits.permute(0, 2, 3, 1).reshape(-1, self.num_classes),
                labels.flatten(),
                valid_cells.flatten().float(),
                avg_factor=normalizer,
            ),
            loss_perspective_bbox=F.smooth_l1_loss(
                regression[positive],
                boxes[positive],
                reduction="sum",
            )
            / normalizer,
            loss_perspective_centerness=F.binary_cross_entropy_with_logits(
                quality[positive],
                centerness[positive],
                reduction="sum",
            )
            / normalizer,
        )

    @torch.no_grad()
    def _targets(self, sample, projection, view_sizes, cells, stride, valid_cells):
        instances = sample.gt_instances_3d
        sizes = instances.bboxes_3d.tensor[:, 3:6].to(cells)
        yaw = instances.bboxes_3d.yaw.to(cells)
        classes = instances.labels_3d.to(cells.device)
        labels = torch.full_like(valid_cells, self.num_classes, dtype=torch.long)
        targets = cells.new_zeros((*labels.shape, 8))
        centerness = cells.new_zeros(labels.shape)
        if not len(classes):
            return labels, targets, centerness

        centres = instances.bboxes_3d.gravity_center.to(cells)
        linear = projection[..., :3].transpose(1, 2)
        camera = centres @ linear + projection[..., 3].unsqueeze(-2)
        depth = camera[..., 2:3]
        pixels = camera[..., :2] / depth.clamp_min(1e-5)
        visible = (
            (depth[..., 0] > 1e-5)
            & ((pixels >= 0) & (pixels < view_sizes[:, None])).all(-1)
            & (sizes > 0).all(-1)
            & (classes >= 0)
            & (classes < self.num_classes)
        )
        # Assign each image cell to the nearest visible centre in feature pixels.
        grid = pixels / stride
        distances = torch.cdist(cells, grid, compute_mode="donot_use_mm_for_euclid_dist")
        distances = distances.masked_fill(~visible[:, None, :], torch.inf)
        distance, closest = distances.min(dim=-1)
        view, cell = (valid_cells & (distance < self.center_radius)).nonzero(as_tuple=True)
        obj = closest[view, cell]
        labels[view, cell] = classes[obj]
        offsets = grid[view, obj] - cells[cell]
        log_depth = (depth[view, obj] / self.depth_scale).log()

        # The physical size is independent of BEV scale jitter. Projecting the
        # heading through the calibrated camera also handles either image or BEV flips.
        aug = torch.as_tensor(sample.lidar_aug_matrix, dtype=cells.dtype, device=cells.device)
        physical_sizes = sizes[obj] / aug[:3, 0].norm()
        heading = torch.stack((yaw.cos(), yaw.sin(), torch.zeros_like(yaw)), dim=-1) @ linear
        heading = heading[view, obj]
        heading_uv = F.normalize(heading[:, :2] - pixels[view, obj] * heading[:, 2:3], dim=-1)
        targets[view, cell] = torch.cat((offsets, log_depth, physical_sizes.log(), heading_uv), dim=-1)
        centerness[view, cell] = torch.exp(-0.5 * distance[view, cell].square())
        return labels, targets, centerness

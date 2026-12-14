# Copyright (c) OpenMMLab. All rights reserved.
import math

import torch
from mmdet.utils import reduce_mean
from torch import nn
from torch.nn import functional as F

from drivelab.geometry.projection import augmented_camera_projection


@torch.no_grad()
def sparse_depth_targets(points, metas, canvas_shape, feature_shape, *, camera_projection=None):
    """Rasterize nearest keyframe camera-Z returns on the image feature grid."""
    height, width = feature_shape
    targets = []
    with torch.autocast(points[0].device.type, enabled=False):
        if camera_projection is None:
            camera_projection = augmented_camera_projection(metas, points[0].device)
        projection, view_sizes = camera_projection
        stride = projection.new_tensor([canvas_shape[1] / width, canvas_shape[0] / height])
        views = projection.shape[1]
        view_offsets = torch.arange(views, device=projection.device)[:, None] * height * width

        for scan, cameras, sizes in zip(points, projection, view_sizes, strict=True):
            if scan.shape[1] < 5:
                raise ValueError("Sparse depth supervision requires the LiDAR time lag in channel 4.")
            xyz = scan[scan[:, 4] == 0, :3].float()
            camera_xyz = xyz @ cameras[..., :3].transpose(-1, -2) + cameras[:, None, :, 3]
            depth = camera_xyz[..., 2]
            uv = camera_xyz[..., :2] / depth.clamp_min(1e-5)[..., None]
            cells = torch.floor(uv / stride).long()
            x, y = cells.unbind(-1)
            valid = (
                (depth > 1e-5)
                & torch.isfinite(depth)
                & (uv >= 0).all(dim=-1)
                & (uv < sizes[:, None, :]).all(dim=-1)
                & (x < width)
                & (y < height)
                & (((cells + 0.5) * stride) < sizes[:, None, :]).all(dim=-1)
            )
            indices = view_offsets + y * width + x
            target = depth.new_full((views * height * width,), float("inf"))
            target.scatter_reduce_(0, indices[valid], depth[valid], reduce="amin")
            targets.append(target.reshape(views, height, width))
    return torch.stack(targets)


class SparseCameraDepthHead(nn.Module):
    """Supervise camera features at pixels observed by the current LiDAR scan."""

    def __init__(self, in_channels, hidden_channels=32, loss_weight=0.2):
        super().__init__()
        if not math.isfinite(loss_weight) or loss_weight <= 0:
            raise ValueError("Sparse depth loss weight must be finite and positive.")
        self.loss_weight = loss_weight
        self.predictor = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, 1, 1),
        )
        nn.init.constant_(self.predictor[-1].bias, math.log(20.0))

    def forward(self, features):
        log_depth = self.predictor(features.flatten(0, 1))[:, 0]
        return log_depth.unflatten(0, features.shape[:2])

    def loss(self, features, points, metas, canvas_shape, *, camera_projection=None):
        prediction = self(features).float()
        target = sparse_depth_targets(
            points,
            metas,
            canvas_shape,
            prediction.shape[-2:],
            camera_projection=camera_projection,
        )
        observed = target.isfinite()
        error = F.smooth_l1_loss(
            prediction[observed],
            target[observed].log(),
            beta=0.2,
            reduction="sum",
        )
        count = reduce_mean(observed.sum().float()).clamp_min(1)
        return {"loss_lidar_depth": self.loss_weight * error / count}

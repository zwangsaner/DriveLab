# Copyright (c) OpenMMLab. All rights reserved.
import math

import numpy as np
import torch
import torch.nn.functional as F
from mmcv.ops.multi_scale_deform_attn import (
    MultiScaleDeformableAttnFunction,
    multi_scale_deformable_attn_pytorch,
)
from torch import nn

from ...geometry.frames import keyframe_bev2ego


def align_previous_bev(prev_bev, prev_metas, metas, ref_xy, bev_shape, bounds):
    """Sample a previous [B,C,X,Y] BEV at current cell centres on z=0."""
    nx, ny = bev_shape
    batch = len(metas)
    if (
        prev_bev.ndim != 4
        or prev_bev.shape[0] != batch
        or prev_bev.shape[2:] != (nx, ny)
    ):
        raise ValueError("prev_bev must match the current [B,C,X,Y] grid.")
    if len(prev_metas) != batch:
        raise ValueError("Expected one previous pose or None per sample.")

    def global_from_augmented(meta):
        bev_to_global = np.asarray(
            meta["ego2global"], dtype=np.float64
        ) @ keyframe_bev2ego(meta)
        return bev_to_global @ np.linalg.inv(
            np.asarray(meta["lidar_aug_matrix"], dtype=np.float64)
        )

    # Subtract global poses in float64 before moving the small relative transform
    # to the accelerator. The sampling grid maps current positions to the source.
    transforms = [
        np.linalg.solve(global_from_augmented(prev), global_from_augmented(cur))
        if prev is not None
        else np.eye(4)
        for prev, cur in zip(prev_metas, metas)
    ]
    with torch.autocast(prev_bev.device.type, enabled=False):
        matrix = ref_xy.new_tensor(np.stack(transforms), dtype=torch.float32)
        origin = matrix.new_tensor(bounds[:2])
        span = matrix.new_tensor(bounds[3:5]) - origin
        xy = ref_xy.float() * span + origin
        source = xy @ matrix[:, :2, :2].transpose(1, 2) + matrix[:, None, :2, 3]
        uv = (source - origin) / span
        has_prev = torch.tensor([p is not None for p in prev_metas], device=uv.device)
        valid = ((uv >= 0) & (uv < 1)).all(-1) & has_prev[:, None]
        sampled = F.grid_sample(
            prev_bev.transpose(-2, -1).float(),
            (2 * uv - 1).reshape(batch, ny, nx, 2),
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )
    return sampled.flatten(2).transpose(1, 2).to(prev_bev.dtype), valid.unsqueeze(-1)


class TemporalSelfAttention(nn.Module):
    """BEVFormer two-slot deformable attention over aligned history and current BEV."""

    def __init__(self, channels, heads, dropout, points=4):
        super().__init__()
        self.heads = heads
        self.points = points
        self.sampling_offsets = nn.Linear(2 * channels, heads * 2 * points * 2)
        self.attention_weights = nn.Linear(2 * channels, heads * 2 * points)
        self.value_proj = nn.Linear(channels, channels)
        self.output_proj = nn.Linear(channels, channels)
        self.dropout = nn.Dropout(dropout)
        angles = torch.arange(heads) * (2 * math.pi / heads)
        directions = torch.stack((angles.cos(), angles.sin()), dim=-1)
        directions /= directions.abs().amax(-1, keepdim=True)
        rings = (
            directions[:, None, None, :]
            * torch.arange(1, points + 1)[None, None, :, None]
        )
        with torch.no_grad():
            self.sampling_offsets.weight.zero_()
            self.sampling_offsets.bias.copy_(rings.expand(-1, 2, -1, -1).reshape(-1))
            self.attention_weights.weight.zero_()
            self.attention_weights.bias.zero_()
            for projection in (self.value_proj, self.output_proj):
                nn.init.xavier_uniform_(projection.weight)
                projection.bias.zero_()

    def forward(self, query, pos, ref_xy, shapes, history):
        batch, cells, channels = query.shape
        previous = current = query
        if history is not None:
            aligned, valid, current_embedding = history
            previous = torch.where(valid, aligned.to(query.dtype), query)
            current = torch.where(valid, current_embedding, query)
        # Keep the time axis inside each sample until the operator folds B and T.
        pair = torch.cat((previous, query + pos), dim=-1)
        values = self.value_proj(torch.stack((previous, current), dim=1))
        values = values.reshape(2 * batch, cells, self.heads, channels // self.heads)
        offsets = self.sampling_offsets(pair).reshape(
            batch, cells, self.heads, 2, self.points, 2
        )
        offsets = offsets.permute(0, 3, 1, 2, 4, 5)
        weights = self.attention_weights(pair).reshape(
            batch, cells, self.heads, 2, self.points
        )
        weights = weights.float().softmax(-1).permute(0, 3, 1, 2, 4)
        weights = weights.reshape(
            2 * batch, cells, self.heads, 1, self.points
        ).contiguous()
        centres = ref_xy[:, None, :, :, None, :]
        locations = centres + offsets.float() / shapes[0].flip(0)
        locations = locations.reshape(
            2 * batch, cells, self.heads, 1, self.points, 2
        ).contiguous()
        values = values.float().contiguous()
        if values.is_cuda:
            sampled = MultiScaleDeformableAttnFunction.apply(
                values, shapes, shapes.new_zeros(1), locations, weights, 1
            )
        else:
            sampled = multi_scale_deformable_attn_pytorch(
                values, shapes, locations, weights
            )
        update = sampled.reshape(batch, 2, cells, channels).mean(1)
        return query + self.dropout(self.output_proj(update.to(query.dtype)))

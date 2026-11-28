# Copyright (c) OpenMMLab. All rights reserved.
import math

import numpy as np
import torch
from mmcv.ops import MultiScaleDeformableAttention
from mmcv.ops.multi_scale_deform_attn import (
    MultiScaleDeformableAttnFunction,
    multi_scale_deformable_attn_pytorch,
)
from torch import nn

from mmdet3d.registry import MODELS

from .temporal_attention import TemporalSelfAttention, align_previous_bev


def project_reference_points(reference_points, metas, canvas_shape):
    """Project augmented BEV points [Q, Z, 4] onto each padded image.

    Returns normalized edge coordinates [B, N, Q, Z, 2], anchor validity
    and the right/bottom edge of each valid view in the same coordinates.
    Metadata contains raw camera calibration and pixel-centre image affines.
    """

    def stack(key):
        return torch.as_tensor(
            np.stack([meta[key] for meta in metas]),
            dtype=torch.float32,
            device=reference_points.device,
        )

    with torch.autocast(reference_points.device.type, enabled=False):
        raw_projection = torch.as_tensor(
            np.stack(
                [
                    m["ego2img"] if m.get("bev_frame") == "ego" else m["lidar2img"]
                    for m in metas
                ]
            ),
            dtype=torch.float32,
            device=reference_points.device,
        )[..., :3, :]
        lidar_aug = stack("lidar_aug_matrix")
        # Undo the BEV augmentation before applying the physical camera calibration.
        projection = torch.linalg.solve(lidar_aug[:, None], raw_projection, left=False)
        camera = torch.einsum("bnij,qzj->bnqzi", projection, reference_points.float())
        depth = camera[..., 2:3]
        uv = camera[..., :2] / depth.clamp_min(1e-5)
        image_aug = stack("img_aug_matrix")
        uv = (
            torch.einsum("bnij,bnqzj->bnqzi", image_aug[..., :2, :2], uv)
            + image_aug[:, :, None, None, :2, 3]
        )
        height, width = canvas_shape
        canvas = uv.new_tensor([width, height])
        uv = (uv + 0.5) / canvas  # align_corners=False pixel centres
        valid_extent = stack("view_shapes").flip(-1) / canvas
        visible = (
            (depth[..., 0] > 1e-5)
            & (uv >= 0).all(-1)
            & (uv < valid_extent[:, :, None, None]).all(-1)
        )
        return uv.masked_fill(~visible[..., None], 0), visible, valid_extent


class SpatialCrossAttention(nn.Module):
    """Single-level, multi-head deformable attention over visible cameras."""

    def __init__(self, channels, heads, points, heights):
        super().__init__()
        self.heads = heads
        self.points = points
        self.register_buffer(
            "height_index", torch.arange(points) % heights, persistent=False
        )
        self.offsets = nn.Linear(channels, heads * points * 2)
        self.weights = nn.Linear(channels, heads * points)
        self.value_proj = nn.Linear(channels, channels)
        self.output_proj = nn.Linear(channels, channels, bias=False)

        directions = torch.arange(heads) * (2 * math.pi / heads)
        directions = torch.stack((directions.cos(), directions.sin()), -1)
        directions = directions / directions.abs().amax(-1, keepdim=True)
        rings = torch.arange(points) // heights + 1
        with torch.no_grad():
            self.offsets.weight.zero_()
            self.offsets.bias.copy_(
                (directions[:, None] * rings[None, :, None]).flatten()
            )
            self.weights.weight.zero_()
            self.weights.bias.zero_()

    def forward(self, query, image, uv, visible, extent):
        batch, cameras, channels, height, width = image.shape
        heads, points = self.heads, self.points
        values = self.value_proj(image.permute(0, 1, 3, 4, 2))
        # Do not bilinearly mix in features whose centres lie in the padding.
        x = (torch.arange(width, device=query.device) + 0.5) / width
        y = (torch.arange(height, device=query.device) + 0.5) / height
        valid_features = (x < extent[..., 0, None])[:, :, None, :] & (
            y < extent[..., 1, None]
        )[:, :, :, None]
        values = values.masked_fill(~valid_features[..., None], 0)
        values = values.reshape(
            batch, cameras, height * width, heads, channels // heads
        )
        shapes = torch.tensor([[height, width]], device=query.device)
        start = shapes.new_zeros(1)
        scale = uv.new_tensor([width, height])
        updates = []
        for b in range(batch):
            slots = query.new_zeros(query.shape[1:])
            counts = query.new_zeros((query.size(1), 1))
            for n in range(cameras):
                ids = visible[b, n].any(-1).nonzero(as_tuple=True)[0]
                if ids.numel() == 0:
                    continue
                q = query[b, ids]
                offsets = self.offsets(q).reshape(-1, heads, points, 2)
                anchors = uv[b, n, ids][:, self.height_index]
                locations = anchors[:, None] + offsets.float() / scale
                keep = (
                    visible[b, n, ids][:, None, self.height_index]
                    & (locations >= 0).all(-1)
                    & (locations < extent[b, n]).all(-1)
                )
                logits = self.weights(q).float().reshape(-1, heads, points)
                logits = logits.masked_fill(~keep, torch.finfo(logits.dtype).min)
                weights = logits.softmax(-1).masked_fill(~keep, 0)
                locations = locations.masked_fill(~keep[..., None], 0)
                locations = locations[None, :, :, None].contiguous()
                weights = weights[None, :, :, None].contiguous()
                value = values[b, n : n + 1].float().contiguous()
                if value.is_cuda:
                    sampled = MultiScaleDeformableAttnFunction.apply(
                        value, shapes, start, locations, weights, 1
                    )
                else:
                    sampled = multi_scale_deformable_attn_pytorch(
                        value, shapes, locations, weights
                    )
                slots.index_add_(0, ids, sampled[0].to(slots.dtype))
                counts.index_add_(
                    0, ids, keep.any(-1).any(-1, keepdim=True).to(counts.dtype)
                )
            updates.append(slots / counts.clamp_min(1))
        return self.output_proj(torch.stack(updates))


class BEVEncoderLayer(nn.Module):
    def __init__(
        self, channels, heads, points, heights, ffn_channels, dropout, temporal=False
    ):
        super().__init__()
        self.temporal = temporal
        self.self_attn = (
            TemporalSelfAttention(channels, heads, dropout)
            if temporal
            else MultiScaleDeformableAttention(
                embed_dims=channels,
                num_heads=heads,
                num_levels=1,
                num_points=4,
                batch_first=True,
                dropout=dropout,
            )
        )
        self.cross_attn = SpatialCrossAttention(channels, heads, points, heights)
        self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels)
        self.norm3 = nn.LayerNorm(channels)
        self.dropout = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(channels, ffn_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_channels, channels),
        )

    def forward(
        self, query, pos, ref_xy, bev_shape, image, uv, visible, extent, history=None
    ):
        if self.temporal:
            query = self.self_attn(query, pos, ref_xy, bev_shape, history)
        else:
            query = self.self_attn(
                query,
                value=query,
                query_pos=pos,
                reference_points=ref_xy,
                spatial_shapes=bev_shape,
                level_start_index=bev_shape.new_zeros(1),
            )
        query = self.norm1(query)
        update = self.cross_attn(query + pos, image, uv, visible, extent)
        query = self.norm2(query + self.dropout(update))
        return self.norm3(query + self.dropout(self.ffn(query)))


@MODELS.register_module()
class SingleFrameBEVFormer(nn.Module):
    """Return the encoder embeddings on a metric [B, embed_dims, X, Y] grid."""

    temporal = False

    def __init__(
        self,
        point_cloud_range,
        bev_shape,
        num_cameras,
        embed_dims=256,
        num_heights=4,
        num_layers=2,
        num_heads=8,
        num_points=8,
        ffn_channels=512,
        dropout=0.1,
    ):
        super().__init__()
        if embed_dims % num_heads or embed_dims % 2 or num_points % num_heights:
            raise ValueError(
                "Embedding must split into heads and XY halves. "
                "sampling points must split across all heights."
            )
        self.bev_shape = tuple(bev_shape)  # (nx, ny)
        self.point_cloud_range = tuple(point_cloud_range)
        nx, ny = self.bev_shape
        x, y, z, xmax, ymax, zmax = point_cloud_range
        v, u = torch.meshgrid(
            (torch.arange(ny) + 0.5) / ny, (torch.arange(nx) + 0.5) / nx, indexing="ij"
        )
        ref_xy = torch.stack((u, v), -1).reshape(-1, 2)
        zs = (torch.arange(num_heights) + 0.5) / num_heights
        refs = torch.ones(nx * ny, num_heights, 4)
        refs[..., 0] = x + ref_xy[:, :1] * (xmax - x)
        refs[..., 1] = y + ref_xy[:, 1:] * (ymax - y)
        refs[..., 2] = z + zs * (zmax - z)
        self.register_buffer("reference_points", refs, persistent=False)
        self.register_buffer("ref_xy", ref_xy, persistent=False)
        self.query = nn.Embedding(nx * ny, embed_dims)
        self.col_pos = nn.Embedding(nx, embed_dims // 2)
        self.row_pos = nn.Embedding(ny, embed_dims // 2)
        self.camera_embed = nn.Embedding(num_cameras, embed_dims)
        self.layers = nn.ModuleList(
            [
                BEVEncoderLayer(
                    embed_dims,
                    num_heads,
                    num_points,
                    num_heights,
                    ffn_channels,
                    dropout,
                    temporal=self.temporal,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, features, metas, canvas_shape):
        return self._encode(features, metas, canvas_shape, None)

    def _encode(self, features, metas, canvas_shape, history):
        batch, cameras, channels = features.shape[:3]
        if cameras != self.camera_embed.num_embeddings:
            raise ValueError("Camera count must match the configured camera order.")
        uv, visible, extent = project_reference_points(
            self.reference_points, metas, canvas_shape
        )
        if uv.shape[:2] != (batch, cameras):
            raise ValueError("Each image needs its own sample and camera calibration.")
        nx, ny = self.bev_shape
        image = features + self.camera_embed.weight[None, :, :, None, None]
        pos = torch.cat(
            (
                self.col_pos.weight.expand(ny, -1, -1),
                self.row_pos.weight[:, None].expand(-1, nx, -1),
            ),
            -1,
        )
        pos = pos.reshape(1, nx * ny, channels)
        query = self.query.weight.expand(batch, -1, -1)
        if history is not None:
            # BEVFormer keeps the two value slots fixed across encoder layers.
            history = (*history, query)
        ref_xy = self.ref_xy[None, :, None].expand(batch, -1, -1, -1)
        bev_shape = torch.tensor([[ny, nx]], device=features.device)
        for layer in self.layers:
            query = layer(
                query, pos, ref_xy, bev_shape, image, uv, visible, extent, history
            )
        bev_xy = query.reshape(batch, ny, nx, channels).permute(0, 3, 2, 1)
        return bev_xy.contiguous()


@MODELS.register_module()
class TemporalBEVFormer(SingleFrameBEVFormer):
    """Use the previous camera encoder output as temporal self-attention memory."""

    temporal = True

    def forward(self, features, metas, canvas_shape, prev_bev=None, prev_metas=None):
        history = None
        if prev_bev is not None:
            if prev_metas is None:
                raise ValueError("prev_metas is required to align prev_bev.")
            history = align_previous_bev(
                prev_bev,
                prev_metas,
                metas,
                self.ref_xy,
                self.bev_shape,
                self.point_cloud_range,
            )
        return self._encode(features, metas, canvas_shape, history)

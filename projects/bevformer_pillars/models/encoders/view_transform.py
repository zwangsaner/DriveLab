# Copyright (c) OpenMMLab. All rights reserved.
import math
from itertools import accumulate
from typing import NamedTuple

import numpy as np
import torch
from mmcv.ops import MultiScaleDeformableAttention
from mmcv.ops.multi_scale_deform_attn import (
    MultiScaleDeformableAttnFunction,
    multi_scale_deformable_attn_pytorch,
)
from mmengine.model import BaseModule
from mmengine.registry import MODELS
from torch import Tensor, nn

from .temporal_attention import TemporalSelfAttention, align_previous_bev


def augmented_camera_projection(metas, device):
    """Map augmented BEV XYZ to augmented image-edge coordinates and camera depth."""

    def stack(key):
        return torch.as_tensor(
            np.stack([meta[key] for meta in metas]),
            dtype=torch.float32,
            device=device,
        )

    with torch.autocast(device.type, enabled=False):
        raw_projection = torch.as_tensor(
            np.stack([m["ego2img"] if m.get("bev_frame") == "ego" else m["lidar2img"] for m in metas]),
            dtype=torch.float32,
            device=device,
        )[..., :3, :]
        lidar_aug = stack("lidar_aug_matrix")
        projection = torch.linalg.solve(lidar_aug[:, None], raw_projection, left=False)
        image_aug = stack("img_aug_matrix")
        # Metadata stores pixel-centre affines. The feature grids use pixel edges.
        rows = image_aug[..., :2, :2] @ projection[..., :2, :]
        rows = rows + (image_aug[..., :2, 3:4] + 0.5) * projection[..., 2:3, :]
        return torch.cat((rows, projection[..., 2:3, :]), dim=-2), stack("view_shapes").flip(-1)


def project_reference_points(reference_points, metas, canvas_shape, *, height_offsets=None, camera_projection=None):
    """Project [Q, Z, 4] anchors with optional per-sample [B, Q, Z] height offsets."""
    with torch.autocast(reference_points.device.type, enabled=False):
        if camera_projection is None:
            camera_projection = augmented_camera_projection(metas, reference_points.device)
        projection, view_sizes = camera_projection
        anchors = reference_points.float()
        if height_offsets is None:
            camera = torch.einsum("bnij,qzj->bnqzi", projection, anchors)
        else:
            if height_offsets.shape != (len(metas), *anchors.shape[:2]):
                raise ValueError("Expected one height offset per sample, query and reference height.")
            anchors = anchors.expand(len(metas), -1, -1, -1).clone()
            anchors[..., 2] += height_offsets
            camera = torch.einsum("bnij,bqzj->bnqzi", projection, anchors)
        depth = camera[..., 2:3]
        uv = camera[..., :2] / depth.clamp_min(1e-5)
        height, width = canvas_shape
        canvas = uv.new_tensor([width, height])
        uv = uv / canvas
        valid_extent = view_sizes / canvas
        visible = (depth[..., 0] > 1e-5) & (uv >= 0).all(-1) & (uv < valid_extent[:, :, None, None]).all(-1)
        return uv.masked_fill(~visible[..., None], 0), visible, valid_extent


class _SpatialAttentionInputs(NamedTuple):
    tokens: Tensor
    padding_mask: Tensor
    shapes: Tensor
    start: Tensor
    scale: Tensor
    visible_indices: tuple[tuple[Tensor, ...], ...]


class SpatialCrossAttention(nn.Module):
    """Deformable attention with a fixed point budget over visible cameras and levels."""

    def __init__(self, channels, heads, points, heights, num_levels=1):
        super().__init__()
        if min(points, heights, num_levels) < 1 or points % (heights * num_levels):
            raise ValueError("Sampling points must split evenly across image levels and reference heights.")
        self.heads = heads
        self.points = points
        self.num_levels = num_levels
        self.points_per_level = points // num_levels
        self.register_buffer("height_index", torch.arange(points) % heights, persistent=False)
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
            self.offsets.bias.copy_((directions[:, None] * rings[None, :, None]).flatten())
            self.weights.weight.zero_()
            self.weights.bias.zero_()

    @staticmethod
    def _image_tokens(image, extent):
        height, width = image.shape[-2:]
        # Do not bilinearly mix in features whose centres lie in the padding.
        x = (torch.arange(width, device=image.device) + 0.5) / width
        y = (torch.arange(height, device=image.device) + 0.5) / height
        valid_features = (x < extent[..., 0, None])[:, :, None, :] & (y < extent[..., 1, None])[:, :, :, None]
        return image.permute(0, 1, 3, 4, 2).flatten(2, 3), valid_features.flatten(2, 3)

    def prepare_inputs(self, image, uv, visible, extent):
        levels = (image,) if torch.is_tensor(image) else image
        if len(levels) != self.num_levels:
            raise ValueError("The number of image feature maps must match the spatial attention configuration.")
        tokens, masks = zip(*(self._image_tokens(level, extent) for level in levels))
        tokens = tokens[0] if self.num_levels == 1 else torch.cat(tokens, dim=2)
        valid_features = masks[0] if self.num_levels == 1 else torch.cat(masks, dim=2)
        level_shapes = [level.shape[-2:] for level in levels]
        shapes = torch.tensor(level_shapes, device=uv.device)
        start = shapes.new_tensor([0, *accumulate(h * w for h, w in level_shapes[:-1])])
        scale = uv.new_tensor([(w, h) for h, w in level_shapes for _ in range(self.points_per_level)])
        visible_indices = tuple(
            tuple(camera.nonzero(as_tuple=True)[0] for camera in sample) for sample in visible.any(-1)
        )
        return _SpatialAttentionInputs(tokens, ~valid_features[..., None], shapes, start, scale, visible_indices)

    def forward(self, query, image, uv, visible, extent, height_bias=None, *, prepared=None):
        if prepared is None:
            prepared = self.prepare_inputs(image, uv, visible, extent)
        tokens, padding_mask, shapes, start, scale, visible_indices = prepared
        batch, cameras, _, channels = tokens.shape
        heads, points = self.heads, self.points
        p = self.points_per_level
        values = self.value_proj(tokens).masked_fill(padding_mask, 0)
        values = values.reshape(batch, cameras, -1, heads, channels // heads)
        # Shared views let autograd assemble disjoint gradients once per dimension.
        biases = height_bias.unbind(0) if height_bias is not None else (None,) * batch
        samples = zip(query.unbind(0), values.unbind(0), uv.unbind(0), biases, visible_indices, strict=True)
        updates = []
        for b, (sample_query, sample_values, sample_uv, bias, sample_indices) in enumerate(samples):
            slots = sample_query.new_zeros(sample_query.shape)
            counts = sample_query.new_zeros((sample_query.size(0), 1))
            views = zip(sample_values.split(1, dim=0), sample_uv.unbind(0), sample_indices, strict=True)
            for n, (value, camera_uv, ids) in enumerate(views):
                if ids.numel() == 0:
                    continue
                q = sample_query[ids]
                offsets = self.offsets(q).reshape(-1, heads, points, 2)
                anchors = camera_uv[ids][:, self.height_index]
                locations = anchors[:, None] + offsets.float() / scale
                keep = (
                    visible[b, n, ids][:, None, self.height_index]
                    & (locations >= 0).all(-1)
                    & (locations < extent[b, n]).all(-1)
                )
                logits = self.weights(q).float().reshape(-1, heads, points)
                if bias is not None:
                    logits = logits + bias[ids][:, None, self.height_index]
                logits = logits.masked_fill(~keep, torch.finfo(logits.dtype).min)
                weights = logits.softmax(-1).masked_fill(~keep, 0)
                locations = locations.masked_fill(~keep[..., None], 0)
                locations = locations.reshape(1, -1, heads, self.num_levels, p, 2).contiguous()
                weights = weights.reshape(1, -1, heads, self.num_levels, p).contiguous()
                value = value.float().contiguous()
                if value.is_cuda:
                    sampled = MultiScaleDeformableAttnFunction.apply(value, shapes, start, locations, weights, 1)
                else:
                    sampled = multi_scale_deformable_attn_pytorch(value, shapes, locations, weights)
                slots.index_add_(0, ids, sampled.squeeze(0).to(slots.dtype))
                counts.index_add_(0, ids, keep.any(-1).any(-1, keepdim=True).to(counts.dtype))
            updates.append(slots / counts.clamp_min(1))
        return self.output_proj(torch.stack(updates))


class BEVEncoderLayer(nn.Module):
    def __init__(self, channels, heads, points, heights, ffn_channels, dropout, temporal=False, num_image_levels=1):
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
        self.cross_attn = SpatialCrossAttention(channels, heads, points, heights, num_levels=num_image_levels)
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
        self,
        query,
        pos,
        ref_xy,
        bev_shape,
        image,
        uv,
        visible,
        extent,
        history=None,
        height_bias=None,
        *,
        prepared=None,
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
        update = self.cross_attn(query + pos, image, uv, visible, extent, height_bias, prepared=prepared)
        query = self.norm2(query + self.dropout(update))
        return self.norm3(query + self.dropout(self.ffn(query)))


@MODELS.register_module()
class SingleFrameBEVFormer(BaseModule):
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
        init_cfg=None,
        num_image_levels=1,
    ):
        super().__init__(init_cfg=init_cfg)
        if embed_dims % num_heads or embed_dims % 2:
            raise ValueError("Embedding must split into heads and XY halves.")
        self.num_image_levels = num_image_levels
        self.bev_shape = tuple(bev_shape)  # (nx, ny)
        self.point_cloud_range = tuple(point_cloud_range)
        nx, ny = self.bev_shape
        x, y, z, xmax, ymax, zmax = point_cloud_range
        v, u = torch.meshgrid((torch.arange(ny) + 0.5) / ny, (torch.arange(nx) + 0.5) / nx, indexing="ij")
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
                    num_image_levels=self.num_image_levels,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, features, metas, canvas_shape, *, height_bias=None, height_offsets=None, camera_projection=None):
        return self._encode(
            features,
            metas,
            canvas_shape,
            None,
            height_bias,
            height_offsets,
            camera_projection=camera_projection,
        )

    def _encode(
        self,
        features,
        metas,
        canvas_shape,
        history,
        height_bias=None,
        height_offsets=None,
        *,
        camera_projection=None,
    ):
        levels = (features,) if torch.is_tensor(features) else features
        if len(levels) != self.num_image_levels:
            raise ValueError("The camera encoder needs the configured number of FPN levels.")
        batch, cameras, channels = levels[0].shape[:3]
        if cameras != self.camera_embed.num_embeddings:
            raise ValueError("Camera count must match the configured camera order.")
        uv, visible, extent = project_reference_points(
            self.reference_points,
            metas,
            canvas_shape,
            height_offsets=height_offsets,
            camera_projection=camera_projection,
        )
        if uv.shape[:2] != (batch, cameras):
            raise ValueError("Each image needs its own sample and camera calibration.")
        nx, ny = self.bev_shape
        camera_embed = self.camera_embed.weight[None, :, :, None, None]
        images = tuple(level + camera_embed for level in levels)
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
        bev_shape = torch.tensor([[ny, nx]], device=levels[0].device)
        prepared = self.layers[0].cross_attn.prepare_inputs(images, uv, visible, extent) if self.layers else None
        for layer in self.layers:
            query = layer(
                query,
                pos,
                ref_xy,
                bev_shape,
                images,
                uv,
                visible,
                extent,
                history,
                height_bias,
                prepared=prepared,
            )
        bev_xy = query.reshape(batch, ny, nx, channels).permute(0, 3, 2, 1)
        return bev_xy.contiguous()


@MODELS.register_module()
class TemporalBEVFormer(SingleFrameBEVFormer):
    """Use the previous camera encoder output as temporal self-attention memory."""

    temporal = True

    def forward(self, features, metas, canvas_shape, prev_bev=None, prev_metas=None, *, camera_projection=None):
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
        return self._encode(features, metas, canvas_shape, history, camera_projection=camera_projection)


@MODELS.register_module()
class ResidualTemporalBEVFormer(SingleFrameBEVFormer):
    """Fuse an aligned predecessor into a pretrained single-frame encoder."""

    cache_unfused_bev = True

    def __init__(self, embed_dims=256, **kwargs):
        super().__init__(embed_dims=embed_dims, **kwargs)
        # Keep the single-frame attention layers and use the temporal input protocol.
        self.temporal = True
        hidden = embed_dims // 2
        self.history_fusion = nn.Sequential(
            nn.Conv2d(2 * embed_dims, hidden, 1),
            nn.SiLU(),
            nn.Conv2d(hidden, embed_dims, 3, padding=1),
        )
        nn.init.zeros_(self.history_fusion[-1].weight)
        nn.init.zeros_(self.history_fusion[-1].bias)

    def _history_input(self, current, aligned):
        return aligned - current

    def forward(
        self,
        features,
        metas,
        canvas_shape,
        prev_bev=None,
        prev_metas=None,
        return_memory=False,
        *,
        camera_projection=None,
    ):
        current = super().forward(features, metas, canvas_shape, camera_projection=camera_projection)
        fused = current
        if prev_bev is not None:
            if prev_metas is None:
                raise ValueError("prev_metas is required to align prev_bev.")
            aligned, valid = align_previous_bev(
                prev_bev,
                prev_metas,
                metas,
                self.ref_xy,
                self.bev_shape,
                self.point_cloud_range,
            )
            batch, channels, nx, ny = current.shape
            aligned = aligned.reshape(batch, ny, nx, channels).permute(0, 3, 2, 1)
            valid = valid.reshape(batch, ny, nx, 1).permute(0, 3, 2, 1)
            history = self._history_input(current, aligned.to(current.dtype)).masked_fill(~valid, 0)
            update = self.history_fusion(torch.cat((current, history), dim=1))
            fused = current + update.masked_fill(~valid, 0)
        elif self.training:
            # Empty sums give DDP explicit zero gradients for the fusion parameters on scene starts.
            zero = sum((param.flatten()[:0].sum() for param in self.history_fusion.parameters()), current.new_zeros(()))
            fused = current + zero.to(current)
        return (fused, current) if return_memory else fused


@MODELS.register_module()
class TemporalBEVFormerV2(ResidualTemporalBEVFormer):
    """Concatenate aligned spatial BEVs and reduce channels with a residual block."""

    def _history_input(self, current, aligned):
        return aligned

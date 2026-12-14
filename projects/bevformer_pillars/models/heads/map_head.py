# Copyright (c) OpenMMLab. All rights reserved.
import math

import torch
from mmcv.ops import MultiScaleDeformableAttention
from mmdet.models.losses import FocalLoss
from mmdet.utils import reduce_mean
from mmengine.model import BaseModule
from mmengine.registry import MODELS
from mmengine.structures import InstanceData
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F


class _MapDecoderLayer(nn.Module):
    """Attend across instances, along each line, then to the BEV."""

    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.instance_attn = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True
        )
        self.point_attn = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True
        )
        self.cross_attn = MultiScaleDeformableAttention(
            embed_dims=dim,
            num_heads=heads,
            num_levels=1,
            num_points=4,
            dropout=dropout,
            batch_first=True,
        )
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )
        self.norms = nn.ModuleList(nn.LayerNorm(dim) for _ in range(4))
        self.dropout = nn.Dropout(dropout)
        self.reg = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, 2))
        nn.init.zeros_(self.reg[-1].bias)
        nn.init.zeros_(self.reg[-1].weight)

    def forward(self, q, pos, memory, refs, shapes, mask):
        b, n, p, d = q.shape
        v = q.transpose(1, 2).reshape(b * p, n, d)
        k = (q + pos).transpose(1, 2).reshape(b * p, n, d)
        out = self.instance_attn(k, k, v, attn_mask=mask, need_weights=False)[0]
        q = self.norms[0](q + self.dropout(out.reshape(b, p, n, d).transpose(1, 2)))
        v, k = q.flatten(0, 1), (q + pos).flatten(0, 1)
        out = self.point_attn(k, k, v, need_weights=False)[0]
        q = self.norms[1](q + self.dropout(out.reshape(b, n, p, d)))
        q = self.cross_attn(
            q.flatten(1, 2),
            value=memory,
            query_pos=pos.flatten(1, 2),
            reference_points=refs.reshape(b, n * p, 1, 2),
            spatial_shapes=shapes,
            level_start_index=shapes.new_zeros(1),
        )
        q = self.norms[2](q.reshape(b, n, p, d))
        return self.norms[3](q + self.dropout(self.ffn(q)))


def _point_orders(points, closed):
    """Pack valid traversals and retain the original target indices for matching."""
    n_open = len(points) - int(closed.sum())
    indices = torch.arange(len(points), device=points.device)
    if 0 < n_open < len(points):
        indices = closed.long().argsort(stable=True)
    blocks, groups = [], []
    start = 0
    for is_closed, group in ((False, indices[:n_open]), (True, indices[n_open:])):
        if not len(group):
            continue
        lines = points if len(group) == len(points) else points[group]
        if is_closed:
            p = lines.size(1) - 1
            offsets = torch.arange(p, device=points.device)
            cycles = lines[:, (offsets[:, None] + offsets) % p]
            cycles = torch.cat((cycles, cycles[:, :, :1]), dim=2)
            orders = torch.cat((cycles, cycles.flip(2)), dim=1)
        else:
            orders = torch.stack((lines, lines.flip(1)), dim=1)
        count = orders.size(1)
        first = start + torch.arange(len(group), device=points.device) * count
        groups.append((group, count, first))
        blocks.append(orders.flatten(0, 1))
        start += len(group) * count
    if not blocks:
        return points, groups
    return (torch.cat(blocks) if len(blocks) > 1 else blocks[0]), groups


@MODELS.register_module()
class MapTRv2Head(BaseModule):
    """MapTRv2 vector decoder and training losses for a shared metric BEV."""

    def __init__(
        self,
        in_channels,
        point_cloud_range,
        bev_grid_range,
        num_classes=3,
        num_points=20,
        num_one2one=50,
        num_one2many=100,
        k_one2many=2,
        embed_dims=128,
        num_heads=8,
        num_layers=3,
        dropout=0.1,
        max_per_img=50,
        cls_weight=2.0,
        pts_weight=5.0,
        dir_weight=0.005,
        bev_seg_weight=1.0,
        init_cfg=None,
    ):
        super().__init__(init_cfg=init_cfg)
        if (
            num_points < 3
            or num_one2one < 1
            or num_one2many < 0
            or k_one2many < 1
            or num_layers < 1
        ):
            raise ValueError("Invalid map query, point or layer count.")
        self.num_points = num_points
        self.num_one2one, self.num_one2many = num_one2one, num_one2many
        self.k_one2many = k_one2many
        self.num_classes, self.max_per_img = num_classes, max_per_img
        self.cls_weight, self.pts_weight = cls_weight, pts_weight
        self.dir_weight, self.bev_seg_weight = dir_weight, bev_seg_weight
        self.loss_cls = FocalLoss(use_sigmoid=True, gamma=2.0, alpha=0.25, reduction="sum")
        roi = torch.tensor(point_cloud_range, dtype=torch.float32)
        grid = torch.tensor(bev_grid_range, dtype=torch.float32)
        self.register_buffer("origin", roi[:2], persistent=False)
        self.register_buffer("span", roi[3:5] - roi[:2], persistent=False)
        self.register_buffer("grid_origin", grid[:2], persistent=False)
        self.register_buffer("grid_span", grid[3:5] - grid[:2], persistent=False)
        self.project = nn.Conv2d(in_channels, embed_dims, 1)
        self.instance_embed = nn.Embedding(num_one2one + num_one2many, 2 * embed_dims)
        self.point_embed = nn.Embedding(num_points, 2 * embed_dims)
        self.reference = nn.Linear(embed_dims, 2)
        self.layers = nn.ModuleList(
            _MapDecoderLayer(embed_dims, num_heads, dropout) for _ in range(num_layers)
        )
        self.classifiers = nn.ModuleList()
        for _ in self.layers:
            branch = nn.Sequential(
                nn.Linear(embed_dims, embed_dims),
                nn.LayerNorm(embed_dims),
                nn.ReLU(),
                nn.Linear(embed_dims, num_classes),
            )
            nn.init.constant_(branch[-1].bias, math.log(0.01 / 0.99))
            self.classifiers.append(branch)
        if bev_seg_weight:
            self.seg = nn.Conv2d(embed_dims, 1, 1)

    def forward(self, bev, with_aux=None, *, last_only=False):
        with_aux = self.training if with_aux is None else with_aux
        n = self.num_one2one + (self.num_one2many if with_aux else 0)
        # The shared detector BEV is [B,C,X,Y]. Deformable attention indexes
        # [H=Y,W=X] with reference coordinates ordered (x,y).
        memory = self.project(bev).transpose(2, 3).contiguous()
        b, _, ny, nx = memory.shape
        seg = self.seg(memory) if self.bev_seg_weight and with_aux else None
        memory = memory.flatten(2).transpose(1, 2).contiguous()
        shapes = torch.tensor([[ny, nx]], device=bev.device)
        embeds = self.instance_embed.weight[:n, None] + self.point_embed.weight
        pos, q = embeds.expand(b, -1, -1, -1).chunk(2, dim=-1)
        refs = self.reference(pos).sigmoid()
        group = torch.arange(n, device=bev.device) >= self.num_one2one
        mask = (group[:, None] != group) if n > self.num_one2one else None
        logits, points = [], []
        for i, (layer, classifier) in enumerate(zip(self.layers, self.classifiers)):
            grid_refs = (
                refs * self.span + self.origin - self.grid_origin
            ) / self.grid_span
            q = layer(q, pos, memory, grid_refs, shapes, mask)
            refined = (torch.logit(refs.float(), eps=1e-5) + layer.reg(q)).sigmoid()
            if not last_only or i == len(self.layers) - 1:
                logits.append(classifier(q.mean(dim=2)))
                points.append(refined)
            refs = refined.detach()
        return dict(logits=torch.stack(logits), points=torch.stack(points), bev_seg=seg)

    @torch.no_grad()
    def _match(self, logits, pred, labels, orders, groups, repeats):
        prob = logits.float().sigmoid()
        neg = -0.75 * prob.square() * (1 - prob).clamp_min(1e-8).log()
        pos = -0.25 * (1 - prob).square() * prob.clamp_min(1e-8).log()
        distances = torch.cdist(pred.float().flatten(1), orders.flatten(1), p=1)
        if len(groups) == 1:
            _, count, first = groups[0]
            dist, offset = distances.reshape(len(pred), len(labels), count).min(dim=-1)
            order = first + offset
        else:
            dist = distances.new_empty((len(pred), len(labels)))
            order = labels.new_empty((len(pred), len(labels)))
            start = 0
            for indices, count, first in groups:
                end = start + len(indices) * count
                best, offset = distances[:, start:end].reshape(len(pred), len(indices), count).min(dim=-1)
                dist[:, indices] = best
                order[:, indices] = first + offset
                start = end
        classification_cost = (pos - neg)[:, labels]
        cost = self.cls_weight * classification_cost + self.pts_weight * dist
        rows, cols = linear_sum_assignment(cost.repeat(1, repeats).cpu().numpy())
        rows = torch.as_tensor(rows, device=pred.device)
        cols = torch.as_tensor(cols, device=pred.device) % len(labels)
        return rows, labels[cols], orders[order[rows, cols]]

    def _group_loss(self, logits, points, targets, repeats):
        logits, points = logits.float(), points.float()
        classes = torch.zeros_like(logits)
        pts_loss = points.sum() * 0.0
        dir_loss = points.sum() * 0.0
        count = 0
        for b, (labels, orders, groups) in enumerate(targets):
            if not len(labels):
                continue
            rows, matched_labels, dest = self._match(
                logits[b], points[b], labels, orders, groups, repeats
            )
            classes[b, rows, matched_labels] = 1
            src = points[b, rows]
            pts_loss = pts_loss + F.l1_loss(src, dest, reduction="sum")
            src_dir = src.diff(dim=1) * self.span
            dst_dir = dest.diff(dim=1) * self.span
            cosine = F.cosine_similarity(src_dir, dst_dir, dim=-1, eps=1e-6)
            dir_loss = dir_loss + ((1 - cosine) * (dst_dir.norm(dim=-1) > 1e-6)).sum()
            count += len(rows)
        denom = reduce_mean(points.new_tensor(float(count))).clamp_min(1.0)
        return dict(
            loss_cls=self.cls_weight * self.loss_cls(logits, classes) / denom,
            loss_pts=self.pts_weight * pts_loss / denom,
            loss_dir=self.dir_weight * dir_loss / denom,
        )

    def loss(self, bev, samples):
        out = self(bev, with_aux=True)
        targets = []
        for sample in samples:
            gt = sample.gt_map_vectors
            orders, groups = _point_orders(
                (gt.points - self.origin) / self.span, gt.closed
            )
            targets.append((gt.labels, orders, groups))
        losses = {}
        groups = [("", slice(0, self.num_one2one), 1)]
        if self.num_one2many:
            auxiliary = slice(self.num_one2one, None)
            groups.append(("one2many.", auxiliary, self.k_one2many))
        layers = zip(out["logits"], out["points"])
        for i, (logits, points) in enumerate(layers):
            layer = "" if i == len(self.layers) - 1 else f"d{i}."
            for name, group, repeats in groups:
                terms = self._group_loss(
                    logits[:, group], points[:, group], targets, repeats
                )
                losses.update({f"map.{layer}{name}{k}": v for k, v in terms.items()})
        if self.bev_seg_weight:
            mask = torch.stack([s.gt_map_mask.data for s in samples]).float()
            losses["map.loss_bev_seg"] = self.bev_seg_weight * (
                F.binary_cross_entropy_with_logits(
                    out["bev_seg"].float(), mask, pos_weight=mask.new_tensor(4.0)
                )
            )
        return losses

    def predict(self, bev):
        out = self(bev, with_aux=False, last_only=True)
        results = []
        for logits, points in zip(out["logits"][-1], out["points"][-1]):
            prob = logits.sigmoid().flatten()
            scores, ids = prob.topk(min(self.max_per_img, prob.numel()))
            xy = points[ids // self.num_classes] * self.span + self.origin
            results.append(
                InstanceData(scores=scores, labels=ids % self.num_classes, points=xy)
            )
        return results

# Copyright (c) OpenMMLab. All rights reserved.
"""Match open lines and closed boundaries independently of vertex ordering."""

import torch
from mmdet.utils import reduce_mean
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F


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


class VectorMatching:
    """Order-invariant matching and losses for sparse map queries."""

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
            rows, matched_labels, dest = self._match(logits[b], points[b], labels, orders, groups, repeats)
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

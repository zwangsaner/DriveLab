"""Task-specific 3D queries. Only the image feature maps are dense."""

import math

import numpy as np
import torch
from mmdet.models.losses import FocalLoss
from mmengine.structures import InstanceData
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F
from torchvision.ops import sigmoid_focal_loss

from mmdet3d.structures import LiDARInstance3DBoxes

from ..encoders.sparse_camera import ProjectAndSample, QueryAttention
from .vector_matching import VectorMatching, _point_orders


def _linear(outputs, bias=0.0):
    layer = nn.Linear(128, outputs)
    nn.init.normal_(layer.weight, std=0.001)
    nn.init.constant_(layer.bias, bias)
    return layer


def _homogeneous(xyz):
    return torch.cat((xyz, torch.ones_like(xyz[..., :1])), -1)


class ImageUpdate(nn.Module):
    """Pool current views and optionally one previous P4 sample per reference."""

    def __init__(self, image_size, point_count, temporal):
        super().__init__()
        self.sample = ProjectAndSample(image_size)
        self.weights = nn.Linear(128, 6 * point_count)
        self.proj = nn.Linear(128, 128, bias=False)
        self.norm = nn.LayerNorm(128)
        if temporal:
            self.history_proj = nn.Linear(128, 128, bias=False)
            self.gate = nn.Linear(128, 1)

    def forward(self, query, xyz, feature, projection, history):
        logits = self.weights(query).reshape(-1, 6, xyz.size(1)).permute(1, 0, 2)
        points = _homogeneous(xyz)
        current = self.sample(feature, projection, points, logits)
        update = self.proj(current)
        if history is not None:
            prev, aligned = history
            memory = self.sample(prev, aligned, points[:, :1], logits[:, :, :1])
            update = update + self.gate(query).sigmoid() * self.history_proj(memory)
        return self.norm(query + update)


class Context(nn.Module):
    """Global attention over boxes/lines, local groups for occupancy."""

    def __init__(self, exchange=False):
        super().__init__()
        self.attention = QueryAttention()
        self.exchange = QueryAttention() if exchange else None
        self.ffn = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, 128))
        self.norm = nn.LayerNorm(128)

    def forward(self, x):
        x = self.attention(x)
        if self.exchange is not None:
            x = x + self.exchange(x.mean(1).unsqueeze(0)).transpose(0, 1)
        return self.norm(x + self.ffn(x))


def _xy_seeds(n, bounds):
    """Staggered rows span the entire ROI, including the long forward section."""
    x, y, _, xmax, ymax, _ = bounds
    rows = max(1, round(math.sqrt(n * (ymax - y) / (xmax - x))))
    centres = []
    for row in range(rows):
        cols = n // rows + (row < n % rows)
        for col in range(cols):
            centres.append(
                (x + (col + 0.25 + 0.5 * (row % 2)) / cols * (xmax - x), y + (row + 0.5) / rows * (ymax - y))
            )
    return torch.tensor(centres, dtype=torch.float32)


def box_seeds(num_queries, bounds, focus_queries=0, focus_xy=None):
    """Preserve a full-range lattice when adding extra queries around the vehicle."""
    if not 0 <= focus_queries < num_queries:
        raise ValueError("Reserve at least one detection query for the full ROI.")
    xy = _xy_seeds(num_queries - focus_queries, bounds)
    if not focus_queries:
        return xy
    x, y, xmax, ymax = focus_xy
    if not (bounds[0] <= x < xmax <= bounds[3] and bounds[1] <= y < ymax <= bounds[4]):
        raise ValueError("Detection focus must be inside the task ROI.")
    inner = _xy_seeds(focus_queries, (x, y, bounds[2], xmax, ymax, bounds[5]))
    return torch.cat((xy, inner))


class SparseBoxHead(nn.Module):
    """Iteratively update metric centres, log size, sin/cos yaw and XY speed."""

    def __init__(
        self,
        image_size,
        point_cloud_range,
        num_classes=10,
        num_queries=900,
        max_per_img=300,
        prior_path=None,
        focus_queries=0,
        focus_xy=None,
    ):
        super().__init__()
        self.max_per_img = max_per_img
        self.register_buffer("bounds", torch.tensor(point_cloud_range, dtype=torch.float32))
        xy = box_seeds(num_queries, point_cloud_range, focus_queries, focus_xy)
        if prior_path:
            xy = torch.from_numpy(np.load(prior_path)).float()
            if xy.shape != (num_queries, 2) or not torch.isfinite(xy).all():
                raise ValueError("Expected one finite XY centre per detection query.")
        template = torch.tensor([1.0, math.log(4.0), math.log(1.8), math.log(1.6), 0.0, 1.0, 0.0, 0.0])
        self.anchors = nn.Parameter(torch.cat((xy, template.repeat(num_queries, 1)), 1))
        self.register_buffer("scales", torch.tensor([4.0, 4.0, 1.0, 0.5, 0.5, 0.5, 1.0, 1.0, 2.0, 2.0]))
        self.register_buffer("cost_weights", torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.2, 0.2]))
        self.register_buffer(
            "offsets", torch.cat((torch.zeros(1, 3), torch.eye(3), -torch.eye(3), torch.zeros(1, 3))) * 0.5
        )
        self.query = nn.Parameter(torch.randn(num_queries, 128) * 0.02)
        self.position = nn.Linear(10, 128)
        self.samples = nn.ModuleList(_linear(24) for _ in range(3))
        self.updates = nn.ModuleList(ImageUpdate(image_size, 8, i == 0) for i in range(3))
        self.context = nn.ModuleList(Context() for _ in range(3))
        self.regress = nn.ModuleList(_linear(10) for _ in range(3))
        self.classes = nn.ModuleList(_linear(num_classes, -4.6) for _ in range(3))
        self.quality = nn.ModuleList(nn.Linear(128, 1) for _ in range(3))

    def _points(self, box, offsets):
        local = (self.offsets + 0.5 * offsets.reshape(-1, 8, 3).tanh()) * box[:, None, 3:6].clamp(-4, 4).exp()
        x, y, z = local.unbind(-1)
        sin, cos = F.normalize(box[:, 6:8], dim=-1, eps=1e-4).split(1, -1)
        return box[:, None, :3] + torch.stack((cos * x - sin * y, sin * x + cos * y, z), -1)

    def _inside(self, xyz):
        return ((xyz >= self.bounds[:3]) & (xyz < self.bounds[3:])).all(-1)

    def forward(self, p3, p4, projection, history):
        q, box = self.query, self.anchors
        outputs = []
        for i, level in enumerate((p4, p3, p3)):
            xyz = (box[:, :3] - self.bounds[:3]) / (self.bounds[3:] - self.bounds[:3])
            q = q + self.position(torch.cat((xyz, box[:, 3:]), -1))
            points = self._points(box, self.samples[i](q))
            q = self.updates[i](q, points, level, projection, history if i == 0 else None)
            q = self.context[i](q.unsqueeze(0))[0]
            box = box + self.regress[i](q) * self.scales
            outputs.append((box, self.classes[i](q), self.quality[i](q)[:, 0]))
        return outputs

    def loss(self, outputs, sample):
        gt = sample.gt_instances_3d
        centre, data, labels = gt.bboxes_3d.gravity_center, gt.bboxes_3d.tensor, gt.labels_3d
        keep = self._inside(centre) & (labels >= 0) & (labels < outputs[-1][1].shape[1])
        centre, data, labels = centre[keep], data[keep], labels[keep]
        yaw = data[:, 6:7]
        target = torch.cat(
            (centre, data[:, 3:6].clamp_min(0.01).log(), yaw.sin(), yaw.cos(), data[:, 7:9].nan_to_num()), 1
        ).float()
        norm = max(1, len(labels))
        losses = {}
        for i, (box, logits, quality) in enumerate(outputs):
            box, logits = box.float(), logits.float()
            with torch.no_grad():
                p = logits.sigmoid()[:, labels]
                pos = -0.25 * (1 - p).square() * p.clamp_min(1e-8).log()
                neg = -0.75 * p.square() * (1 - p).clamp_min(1e-8).log()
                distance = torch.cdist(box * self.cost_weights, target * self.cost_weights, p=1)
                rows, cols = linear_sum_assignment((2 * (pos - neg) + 0.25 * distance).cpu().numpy())
                classes = torch.zeros_like(logits)
                classes[rows, labels[cols]] = 1
                confidence = (-(box[rows, :3] - target[cols, :3]).norm(dim=-1)).exp()
            weight = (1.0 if i == 2 else 0.5) / norm
            losses[f"det.d{i}.loss_cls"] = 2 * weight * sigmoid_focal_loss(logits, classes, reduction="sum")
            losses[f"det.d{i}.loss_box"] = 0.25 * weight * ((box[rows] - target[cols]).abs() * self.cost_weights).sum()
            losses[f"det.d{i}.loss_quality"] = weight * F.binary_cross_entropy_with_logits(
                quality[rows].float(), confidence, reduction="sum"
            )
        return losses

    def predict(self, outputs):
        box, logits, quality = outputs[-1]
        scores, labels = logits.sigmoid().max(-1)
        scores = (scores * quality.sigmoid()).sqrt()
        valid = self._inside(box[:, :3])
        indices = scores.masked_fill(~valid, -1).topk(min(self.max_per_img, len(scores))).indices
        indices = indices[valid[indices]]
        box = box[indices]
        dims = box[:, 3:6].clamp(-4, 4).exp()
        yaw = torch.atan2(box[:, 6:7], box[:, 7:8])
        values = torch.cat((box[:, :3], dims, yaw, box[:, 8:]), 1)
        return InstanceData(
            bboxes_3d=LiDARInstance3DBoxes(values, box_dim=9, origin=(0.5, 0.5, 0.5)),
            scores_3d=scores[indices],
            labels_3d=labels[indices],
        )


class SparseVectorHead(VectorMatching, nn.Module):
    """Refine 3D sampling points, supervising polylines in the XY plane."""

    def __init__(self, image_size, point_cloud_range, num_queries=64, num_points=20, num_classes=3):
        super().__init__()
        self.cls_weight, self.pts_weight, self.dir_weight = 2.0, 5.0, 0.005
        self.loss_cls = FocalLoss(use_sigmoid=True, gamma=2.0, alpha=0.25, reduction="sum")
        roi = torch.tensor(point_cloud_range, dtype=torch.float32)
        self.register_buffer("origin", roi[:2])
        self.register_buffer("span", roi[3:5] - roi[:2])
        seed = _xy_seeds(num_queries, point_cloud_range)[:, None].repeat(1, num_points, 1)
        seed[:, :, 0] += torch.linspace(-6, 6, num_points)
        self.reference = nn.Parameter(torch.logit(((seed - self.origin) / self.span).clamp(0.01, 0.99)))
        self.lines = nn.Parameter(torch.randn(num_queries, 1, 128) * 0.02)
        self.points = nn.Parameter(torch.randn(1, num_points, 128) * 0.02)
        self.position = nn.Linear(3, 128)
        self.register_buffer("heights", torch.tensor([0.0, -0.125, 0.125, -0.25, 0.25, -0.5, 0.5, -1.0, 1.0]))
        self.updates = nn.ModuleList(ImageUpdate(image_size, n, i == 0) for i, n in enumerate((9, 3, 3)))
        self.local = nn.ModuleList(nn.Conv1d(128, 128, 3, padding=1) for _ in range(3))
        self.context = nn.ModuleList(Context() for _ in range(3))
        self.regress = nn.ModuleList(_linear(3 if i < 2 else 2) for i in range(3))
        self.classes = nn.ModuleList(_linear(num_classes, -4.6) for _ in range(3))

    def forward(self, p3, p4, projection, history):
        q, ref = self.lines + self.points, self.reference
        height = torch.zeros_like(ref[:, :, :1])
        outputs = []
        for i, level in enumerate((p4, p4, p3)):
            xy = ref.sigmoid()
            q = q + self.position(torch.cat((xy, height), -1))
            z = height + (self.heights if i == 0 else self.heights[:3])
            coords = (xy * self.span + self.origin).unsqueeze(2).expand(-1, -1, z.size(-1), -1)
            xyz = torch.cat((coords, z.unsqueeze(-1)), -1).flatten(0, 1)
            q = self.updates[i](q.flatten(0, 1), xyz, level, projection, history if i == 0 else None).reshape_as(q)
            q = q + self.local[i](q.transpose(1, 2)).transpose(1, 2)
            lines = self.context[i](q.mean(1).unsqueeze(0))[0]
            q = q + lines[:, None]
            delta = self.regress[i](q)
            ref = ref + delta[:, :, :2]
            if i < 2:
                height = height + delta[:, :, 2:].tanh()
            outputs.append((self.classes[i](lines), ref.sigmoid()))
        return outputs

    def loss(self, outputs, sample):
        gt = sample.gt_map_vectors
        targets = [(gt.labels, *_point_orders((gt.points - self.origin) / self.span, gt.closed))]
        losses = {}
        for i, (logits, points) in enumerate(outputs):
            terms = self._group_loss(logits[None], points[None], targets, 1)
            # Match whole lines, but average regression over their sampled vertices.
            terms["loss_pts"] = terms["loss_pts"] / points.size(1)
            losses.update({f"map.d{i}.{key}": value * (1.0 if i == 2 else 0.5) for key, value in terms.items()})
        return losses

    def predict(self, outputs):
        logits, points = outputs[-1]
        scores, labels = logits.sigmoid().max(-1)
        return InstanceData(scores=scores, labels=labels, points=points * self.span + self.origin)

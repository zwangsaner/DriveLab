"""Sparse occupancy. A slot predicts one movable 4x4x4 block of semantic cells."""

from math import prod

import numpy as np
import torch
from mmengine.structures import InstanceData
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from torch import nn
from torch.nn import functional as F
from torchvision.ops import sigmoid_focal_loss

from .sparse_camera import Context, ImageUpdate, _linear


def _spatial_seeds(shape, count, prior_path, ground):
    """Select unique frequent blocks, then interleave XYZ bits for local attention."""
    xyz = np.indices(shape).reshape(3, -1).T
    if prior_path:
        counts = np.load(prior_path, allow_pickle=False)
        if counts.shape != shape or not np.isfinite(counts).all() or (counts < 0).any():
            raise ValueError(f"Expected nonnegative block counts with shape {shape}.")
        score = counts.ravel().astype(float)
    else:
        # Prefer the ground and first layer above it, spreading ties across XY.
        score = -np.abs(xyz[:, 2] + 0.5 - ground - 0.25)
        score += np.random.default_rng(0).random(len(score)) * 0.01
    ids = np.argsort(-score, kind="stable")[:count]
    bits = np.arange(max(shape).bit_length())
    order = ((xyz[ids, :, None] >> bits) & 1) << (3 * bits + np.arange(3)[:, None])
    return torch.from_numpy(ids[order.sum((1, 2)).argsort()])


class SparseBlockHead(nn.Module):
    def __init__(
        self,
        image_size,
        roi_xy,
        z_range,
        output_resolution,
        num_z,
        num_classes=9,
        num_queries=3200,
        prior_path=None,
        presence_threshold=0.5,
    ):
        super().__init__()
        self.grid_range = (*roi_xy[:2], z_range[0], *roi_xy[2:], z_range[1])
        self.block_size = 4 * output_resolution
        self.num_classes, self.presence_threshold = num_classes, presence_threshold
        shape = (np.array(self.grid_range[3:]) - self.grid_range[:3]) / output_resolution
        if not np.allclose(shape, np.rint(shape)) or round(shape[2]) != num_z or min(shape) <= 0:
            raise ValueError("OCC requires whole isotropic voxels and matching num_z.")
        self.shape = tuple(map(round, shape))
        self.blocks = tuple((n + 3) // 4 for n in self.shape)
        if num_queries % 64 or not 0 < num_queries <= prod(self.blocks):
            raise ValueError("OCC queries must fit the block grid and use full groups of 64.")
        self.register_buffer("origin", torch.tensor(self.grid_range[:3], dtype=torch.float32))
        self.register_buffer("extent", torch.tensor(self.shape, dtype=torch.float32) / 4)
        ids = _spatial_seeds(self.blocks, num_queries, prior_path, -z_range[0] / self.block_size)
        self.register_buffer("seed_ids", ids)
        # Keep integer block decoding out of the MDC graph (no int64 Mod kernel).
        self.register_buffer("seed_centres", self._centres(ids))
        self.register_buffer("local_xyz", torch.cartesian_prod(*[torch.arange(4)] * 3), persistent=False)
        self.query = nn.Parameter(torch.randn(num_queries, 128) * 0.02)
        self.position = nn.Linear(3, 128)
        self.offsets = nn.ModuleList(_linear(6) for _ in range(3))
        self.register_buffer("initial_offsets", torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.3]]))
        self.updates = nn.ModuleList(ImageUpdate(image_size, 2, i == 0) for i in range(3))
        self.context = nn.ModuleList(Context(exchange=i == 1) for i in range(3))
        self.location = nn.ModuleList(_linear(4) for _ in range(3))
        self.semantic = nn.Linear(128, 64 * num_classes)

    def _centres(self, ids):
        _, ny, nz = self.blocks
        lower = torch.stack((ids // (ny * nz), ids // nz % ny, ids % nz), -1).float()
        # The final X and Y blocks are only 1 and 2 voxels wide.
        return 0.5 * (lower + torch.minimum(lower + 1, self.extent))

    def forward(self, p3, p4, projection, history):
        q, centres = self.query, self.seed_centres
        states = []
        for i, level in enumerate((p4, p3, p3)):
            q = q + self.position(centres / self.extent)
            xyz = self.origin + self.block_size * centres[:, None]
            samples = xyz + self.initial_offsets + 0.4 * self.offsets[i](q).reshape(-1, 2, 3).tanh()
            q = self.updates[i](q, samples, level, projection, history if i == 0 else None)
            q = self.context[i](q.reshape(-1, 64, 128)).reshape(-1, 128)
            delta = self.location[i](q)
            centres = centres + delta[:, :3]
            states.append((centres, delta[:, 3]))
        return states, self.semantic(q).reshape(-1, 64, self.num_classes)

    def _labels(self, gt):
        if tuple(gt.shape) != self.shape:
            raise ValueError(f"Expected XYZ occupancy {self.shape}, got {tuple(gt.shape)}.")
        padding = tuple(p for n in reversed(self.shape) for p in (0, (-n) % 4))
        x, y, z = self.blocks
        padded = F.pad(gt, padding, value=255).reshape(x, 4, y, 4, z, 4)
        return padded.permute(0, 2, 4, 1, 3, 5).reshape(-1, 64)

    @torch.no_grad()
    def _assignment(self, labels):
        positive = ((labels != 255) & (labels > 0)).any(-1)
        # Exact matches have zero distance and are stable across refinements.
        rows = torch.where(positive[self.seed_ids])[0]
        target = self.seed_ids[rows]
        positive[target] = False
        remaining = torch.where(positive)[0]
        if len(remaining):
            unused = torch.ones_like(self.seed_ids, dtype=torch.bool)
            unused[rows] = False
            free = torch.where(unused)[0]
            distance = cdist(self._centres(remaining).cpu().numpy(), self._centres(self.seed_ids[free]).cpu().numpy())
            assigned, slots = linear_sum_assignment(distance)
            rows = torch.cat((rows, free[slots]))
            target = torch.cat((target, remaining[assigned]))
        return rows, target

    def loss(self, outputs, sample):
        states, semantic = outputs
        labels = self._labels(sample.gt_occ_semantics)
        rows, ids = self._assignment(labels)
        centres = self._centres(ids)
        observed = (labels[self.seed_ids] != 255).any(-1)
        observed[rows] = True
        present = torch.zeros_like(observed, dtype=torch.float32)
        present[rows] = 1
        losses = {}
        for i, (pred, logits) in enumerate(states):
            weight = 1.0 if i == 2 else 0.5
            losses[f"occ.d{i}.loss_location"] = (
                weight * F.smooth_l1_loss(pred[rows].float(), centres, beta=0.25, reduction="sum") / max(1, len(rows))
            )
            losses[f"occ.d{i}.loss_presence"] = (
                weight
                * sigmoid_focal_loss(logits[observed].float(), present[observed], alpha=0.5, reduction="sum")
                / observed.sum().clamp_min(1)
            )
        classes = labels[ids].long().flatten()
        ce = F.cross_entropy(semantic[rows].float().flatten(0, 1), classes, ignore_index=255, reduction="none")
        weights = torch.where(classes == 0, 0.25, 1.0) * (classes != 255)
        losses["occ.loss_semantic"] = (ce * weights).sum() / weights.sum().clamp_min(1)
        return losses

    def decode(self, centres, logits, labels):
        """Resolve collisions and mark padding outside the physical ROI as unknown."""
        valid = ((centres >= 0) & (centres < self.extent)).all(-1) & (logits.sigmoid() >= self.presence_threshold)
        ranked = torch.where(valid)[0]
        ranked = ranked[logits[ranked].argsort(descending=True, stable=True)]
        cells = centres[ranked].floor().long()
        _, ny, nz = self.blocks
        ids = (cells[:, 0] * ny + cells[:, 1]) * nz + cells[:, 2]
        first = ids.new_full((prod(self.blocks),), len(ids))
        first.scatter_reduce_(0, ids, torch.arange(len(ids), device=ids.device), reduce="amin")
        take = first[first < len(ids)]
        indices = cells[take]
        selected = ranked[take]
        xyz = indices[:, None] * 4 + self.local_xyz
        outside = (xyz >= xyz.new_tensor(self.shape)).any(-1)
        classes = labels[selected].to(torch.uint8).masked_fill(outside, 255)
        return InstanceData(indices=indices, scores=logits[selected].sigmoid(), labels=classes)

    def predict(self, outputs):
        states, semantic = outputs
        return self.decode(*states[-1], semantic.argmax(-1))

    def evaluation_grid(self, blocks):
        """The existing metric requires one byte per cell, with absent predictions scored as free."""
        xyz = blocks.indices[:, None] * 4 + self.local_xyz
        valid = blocks.labels != 255
        result = torch.zeros(self.shape, dtype=torch.uint8, device=xyz.device)
        result[tuple(xyz[valid].T)] = blocks.labels[valid]
        return result

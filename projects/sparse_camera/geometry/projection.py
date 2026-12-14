# Copyright (c) OpenMMLab. All rights reserved.
"""Calibrated projection of sparse ego coordinates into multi-view image features."""

import numpy as np
import torch


def augmented_camera_projection(metas, device):
    """Map augmented ego XYZ to augmented image-edge coordinates and camera depth."""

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

# Copyright (c) OpenMMLab. All rights reserved.
from pathlib import Path

import numpy as np
import torch
from mmcv.transforms import BaseTransform

from mmdet3d.registry import TRANSFORMS

from ..geometry.frames import keyframe_bev2ego
from ..geometry.grid import cell_indices, metric_axis
from ..geometry.occ_grid import OccupancyGrid


@TRANSFORMS.register_module()
class LoadOcc3D(BaseTransform):
    """Sample source Occ3D semantics and visibility at augmented BEV voxel centres."""

    def __init__(
        self,
        data_root,
        bev_grid_range,
        bev_shape,
        point_cloud_range,
        num_z=16,
        occ_root=None,
        mask_key="mask_camera",
        source_range=(-40, -40, -1, 40, 40, 5.4),
        source_step=0.4,
        roi_xy=None,
        output_resolution=None,
    ):
        self.root = Path(data_root)
        self.occ_root = Path(occ_root) if occ_root else self.root / "gts"
        self.mask_key = mask_key
        self._scenes = None
        bounds = np.asarray(bev_grid_range, dtype=np.float64)
        self.bev_shape = tuple(bev_shape)
        grid = OccupancyGrid(bounds, self.bev_shape, roi_xy, output_resolution)
        self.full_occ_shape = grid.full_shape
        self.output_xy, self.output_grid_range = grid.window, grid.bounds
        self.axes = (
            grid.axes[0][grid.window[0]],
            grid.axes[1][grid.window[1]],
            metric_axis(bounds[2], num_z, upper=bounds[5], centers=True),
        )
        self.shape = tuple(map(len, self.axes))
        valid = np.asarray(point_cloud_range)
        inside_x, inside_y, inside_z = [
            (axis >= lo) & (axis < hi)
            for axis, lo, hi in zip(self.axes, valid[:3], valid[3:])
        ]
        self.inside_roi = inside_x[:, None, None] & inside_y[None, :, None] & inside_z
        src = np.asarray(source_range, dtype=np.float64)
        step = np.broadcast_to(np.asarray(source_step, dtype=np.float64), (3,))
        if (
            src.shape != (6,)
            or not np.isfinite(src).all()
            or not (
                np.isfinite(step).all()
                and (step > 0).all()
                and (src[3:] > src[:3]).all()
            )
        ):
            raise ValueError(
                "Expected finite increasing Occ3D bounds and positive voxel sizes."
            )
        counts = (src[3:] - src[:3]) / step
        if not np.allclose(counts, np.rint(counts), atol=1e-8, rtol=0):
            raise ValueError("Occ3D source bounds must cover whole voxels.")
        self.src_shape = tuple(np.rint(counts).astype(int))
        self.src_edges = [
            metric_axis(src[i], n, step=step[i]) for i, n in enumerate(self.src_shape)
        ]

    @property
    def centres(self):
        return np.stack(np.meshgrid(*self.axes, indexing="ij", copy=False), axis=-1)

    def _label_path(self, sample):
        explicit = sample.get("occ_path") or sample.get("occ_gt_path")
        if explicit:
            path = Path(explicit)
            rooted = self.root / path
            if rooted.exists() or not path.exists():
                path = rooted
            return path if path.suffix == ".npz" else path / "labels.npz"
        token = sample["token"]
        scene = sample.get("scene_name")
        if scene is None:
            if self._scenes is None:
                self._scenes = {
                    frame.name: folder.name
                    for folder in self.occ_root.iterdir()
                    if folder.is_dir()
                    for frame in folder.iterdir()
                }
            scene = self._scenes.get(token)
            if scene is None:
                raise FileNotFoundError(
                    f"No Occ3D labels for sample {token} under {self.occ_root}"
                )
        return self.occ_root / scene / token / "labels.npz"

    def annotations(self, sample):
        path = self._label_path(sample)
        target_to_source = keyframe_bev2ego(sample) @ np.linalg.inv(
            sample.get("lidar_aug_matrix", np.eye(4))
        )
        with np.load(path, allow_pickle=False) as data:
            semantics = data["semantics"]
            if semantics.shape != self.src_shape:
                raise ValueError(
                    f"{path}: expected Occ3D XYZ {self.src_shape}, got {semantics.shape}"
                )
            mask = data[self.mask_key] if self.mask_key is not None else None
            if mask is not None and mask.shape != semantics.shape:
                raise ValueError(
                    f"{path}: {self.mask_key} must match the semantics grid"
                )
        # Bound coordinate and index storage to one XY plane per dataloader worker.
        target = np.full(self.shape, 255, dtype=np.uint8)
        plane = np.empty((*self.shape[:2], 3), dtype=np.float64)
        plane[..., 0] = self.axes[0][:, None]
        plane[..., 1] = self.axes[1]
        for k, z in enumerate(self.axes[2]):
            plane[..., 2] = z
            ego = plane @ target_to_source[:3, :3].T + target_to_source[:3, 3]
            index = cell_indices(ego, self.src_edges)
            valid = self.inside_roi[..., k] & (
                (index >= 0) & (index < self.src_shape)
            ).all(-1)
            selection = tuple(index[valid].T)
            values = semantics[selection]
            if mask is not None:
                values = np.where(mask[selection], values, 255)
            target[..., k][valid] = values
        return torch.from_numpy(target)

    def transform(self, results):
        results["gt_occ_semantics"] = self.annotations(results)
        return results

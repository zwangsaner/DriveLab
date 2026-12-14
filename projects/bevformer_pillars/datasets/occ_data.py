# Copyright (c) OpenMMLab. All rights reserved.
from math import prod
from pathlib import Path

import numpy as np
import torch
from mmcv.transforms import BaseTransform
from mmengine.registry import TRANSFORMS

from ..geometry.frames import keyframe_bev2ego
from ..geometry.grid import cell_indices, metric_axis
from ..geometry.occ_grid import OccupancyGrid

_IDENTITY_POSE = np.eye(4)


class _LoadOccupancy(BaseTransform):
    def __init__(
        self,
        bev_grid_range,
        bev_shape,
        point_cloud_range,
        *,
        num_z,
        occ_root,
        source_range,
        source_step,
        roi_xy,
        output_resolution,
        z_range,
    ):
        self.occ_root = Path(occ_root)
        self._scenes = None
        self.bev_shape = tuple(bev_shape)
        grid = OccupancyGrid(bev_grid_range, self.bev_shape, roi_xy, output_resolution, z_range)
        self.full_occ_shape = grid.full_shape
        self.output_xy, self.output_grid_range = grid.window, grid.bounds
        zmin, zmax = (bev_grid_range[2], bev_grid_range[5]) if z_range is None else z_range
        self.axes = (
            grid.axes[0][grid.window[0]],
            grid.axes[1][grid.window[1]],
            metric_axis(zmin, num_z, upper=zmax, centers=True),
        )
        self.shape = tuple(map(len, self.axes))
        valid = np.array(point_cloud_range, dtype=np.float64)
        if z_range is not None:
            valid[[2, 5]] = z_range
        inside_x, inside_y, inside_z = [
            (axis >= lo) & (axis < hi) for axis, lo, hi in zip(self.axes, valid[:3], valid[3:])
        ]
        self._inside_xy = inside_x[:, None] & inside_y[None, :]
        self._inside_z = inside_z
        self.inside_roi = self._inside_xy[..., None] & inside_z
        src = np.asarray(source_range, dtype=np.float64)
        step = np.broadcast_to(np.asarray(source_step, dtype=np.float64), (3,))
        if (
            src.shape != (6,)
            or not np.isfinite(src).all()
            or not (np.isfinite(step).all() and (step > 0).all() and (src[3:] > src[:3]).all())
        ):
            raise ValueError("Expected finite increasing occupancy bounds and positive voxel sizes.")
        counts = (src[3:] - src[:3]) / step
        if not np.allclose(counts, np.rint(counts), atol=1e-8, rtol=0):
            raise ValueError("Occupancy source bounds must cover whole voxels.")
        self.src_shape = tuple(np.rint(counts).astype(int))
        self.src_edges = [metric_axis(src[i], n, step=step[i]) for i, n in enumerate(self.src_shape)]
        # Key-ego validation frames share the same axis-aligned voxel lookup.
        source_indices, target_indices = [], []
        for centres, edges, size, inside in zip(
            self.axes, self.src_edges, self.src_shape, (inside_x, inside_y, inside_z)
        ):
            indices = np.searchsorted(edges, centres, side="right") - 1
            valid = inside & (indices >= 0) & (indices < size)
            source_indices.append(indices[valid])
            target_indices.append(np.flatnonzero(valid))
        self._aligned_source = np.ix_(*source_indices)
        self._aligned_target = np.ix_(*target_indices)

    @property
    def centres(self):
        return np.stack(np.meshgrid(*self.axes, indexing="ij", copy=False), axis=-1)

    def _scene_for_sample(self, sample):
        scene = sample.get("scene_name")
        if scene is None:
            if self._scenes is None:
                self._scenes = self._index_scenes()
            token = sample["token"]
            scene = self._scenes.get(token)
            if scene is None:
                raise FileNotFoundError(f"No occupancy labels for sample {token} under {self.occ_root}")
        return scene

    def _planar_indices(self, plane, rotation, offset):
        """Index XY once for yaw, flips, scale and translation, then gather all Z bins."""
        plane[..., 2] = self.axes[2][0]
        source_xy = cell_indices((plane @ rotation + offset)[..., :2], self.src_edges[:2])
        valid_xy = self._inside_xy & ((source_xy >= 0) & (source_xy < self.src_shape[:2])).all(-1)
        target_x, target_y = np.nonzero(valid_xy)
        source_x, source_y = source_xy[valid_xy].T
        z = self.axes[2] * rotation[2, 2] + offset[2]
        source_z = np.searchsorted(self.src_edges[2], z, side="right") - 1
        valid_z = self._inside_z & (source_z >= 0) & (source_z < self.src_shape[2])
        return (target_x[:, None], target_y[:, None], np.flatnonzero(valid_z)), (
            source_x[:, None],
            source_y[:, None],
            source_z[valid_z],
        )

    def annotations(self, sample):
        path = self._label_path(sample)
        target_to_source = keyframe_bev2ego(sample)
        if "lidar_aug_matrix" in sample:
            target_to_source = target_to_source @ np.linalg.inv(sample["lidar_aug_matrix"])
        semantics, mask = self._read_labels(path)
        target = np.full(self.shape, 255, dtype=np.uint8)
        if np.array_equal(target_to_source, _IDENTITY_POSE):
            values = semantics[self._aligned_source]
            if mask is not None:
                values = np.where(mask[self._aligned_source], values, 255)
            target[self._aligned_target] = values
            return torch.from_numpy(target)

        plane = np.empty((*self.shape[:2], 3), dtype=np.float64)
        plane[..., 0] = self.axes[0][:, None]
        plane[..., 1] = self.axes[1]
        rotation = target_to_source[:3, :3].T
        offset = target_to_source[:3, 3]
        if not (rotation[:2, 2].any() or rotation[2, :2].any()):
            output, source = self._planar_indices(plane, rotation, offset)
            values = semantics[source]
            if mask is not None:
                values = np.where(mask[source], values, 255)
            target[output] = values
            return torch.from_numpy(target)

        # Bound the lookup for pitched or rolled frames to one XY plane per worker.
        for k, z in enumerate(self.axes[2]):
            plane[..., 2] = z
            ego = plane @ rotation + offset
            index = cell_indices(ego, self.src_edges)
            valid = self.inside_roi[..., k] & ((index >= 0) & (index < self.src_shape)).all(-1)
            selection = tuple(index[valid].T)
            values = semantics[selection]
            if mask is not None:
                values = np.where(mask[selection], values, 255)
            target[..., k][valid] = values
        return torch.from_numpy(target)

    def transform(self, results):
        results["gt_occ_semantics"] = self.annotations(results)
        return results


@TRANSFORMS.register_module()
class LoadOcc3D(_LoadOccupancy):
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
        z_range=None,
    ):
        self.root = Path(data_root)
        self.mask_key = mask_key
        super().__init__(
            bev_grid_range,
            bev_shape,
            point_cloud_range,
            num_z=num_z,
            occ_root=occ_root or self.root / "gts",
            source_range=source_range,
            source_step=source_step,
            roi_xy=roi_xy,
            output_resolution=output_resolution,
            z_range=z_range,
        )

    def _index_scenes(self):
        return {
            frame.name: folder.name
            for folder in self.occ_root.iterdir()
            if folder.is_dir()
            for frame in folder.iterdir()
        }

    def _label_path(self, sample):
        explicit = sample.get("occ_path") or sample.get("occ_gt_path")
        if explicit:
            path = Path(explicit)
            rooted = self.root / path
            if rooted.exists() or not path.exists():
                path = rooted
            return path if path.suffix == ".npz" else path / "labels.npz"
        return self.occ_root / self._scene_for_sample(sample) / sample["token"] / "labels.npz"

    def _read_labels(self, path):
        with np.load(path, allow_pickle=False) as data:
            semantics = data["semantics"]
            if semantics.shape != self.src_shape:
                raise ValueError(f"{path}: expected Occ3D XYZ {self.src_shape}, got {semantics.shape}")
            mask = data[self.mask_key] if self.mask_key is not None else None
            if mask is not None and mask.shape != semantics.shape:
                raise ValueError(f"{path}: {self.mask_key} must match the semantics grid")
        return semantics, mask


@TRANSFORMS.register_module()
class LoadPanoBenchNuScenes(_LoadOccupancy):
    """Read semantic supervision from the PanoBench-nuScenes vs_0.2 release."""

    SOURCE_RANGE = (-40.0, -40.0, -2.0, 40.0, 40.0, 4.4)
    SOURCE_STEP = 0.2
    NUM_CLASSES = 17

    def __init__(
        self,
        occ_root,
        bev_grid_range,
        bev_shape,
        point_cloud_range,
        *,
        num_z=32,
        roi_xy=None,
        output_resolution=0.2,
        z_range=(-2.0, 4.4),
        class_groups=None,
    ):
        self.class_groups = None
        self._class_lookup = None
        if class_groups is not None:
            groups = tuple((name, tuple(source_ids)) for name, source_ids in class_groups)
            names = [name for name, _ in groups]
            source_ids = [label for _, labels in groups for label in labels]
            if (
                not groups
                or groups[0][1] != (0,)
                or any(not isinstance(name, str) or not name or not labels for name, labels in groups)
                or len(set(names)) != len(names)
                or any(not isinstance(label, (int, np.integer)) for label in source_ids)
                or sorted(source_ids) != list(range(self.NUM_CLASSES))
            ):
                raise ValueError(
                    "PanoBench class groups must partition the source classes, "
                    "with unique names and free space alone at index zero."
                )
            self.class_groups = groups
            self._class_lookup = np.empty(self.NUM_CLASSES, dtype=np.uint8)
            for label, (_, members) in enumerate(groups):
                self._class_lookup[list(members)] = label
        super().__init__(
            bev_grid_range,
            bev_shape,
            point_cloud_range,
            num_z=num_z,
            occ_root=occ_root,
            source_range=self.SOURCE_RANGE,
            source_step=self.SOURCE_STEP,
            roi_xy=roi_xy,
            output_resolution=output_resolution,
            z_range=z_range,
        )

    def _index_scenes(self):
        return {path.stem: path.parent.name for path in self.occ_root.glob("*/*.npz")}

    def _label_path(self, sample):
        return self.occ_root / self._scene_for_sample(sample) / f"{sample['token']}.npz"

    def _read_labels(self, path):
        with np.load(path, allow_pickle=False) as data:
            if (
                not np.array_equal(data["volume_size"], self.src_shape)
                or not np.allclose(data["voxel_origin"], self.SOURCE_RANGE[:3], atol=1e-6, rtol=0)
                or not np.allclose(data["voxel_size"], self.SOURCE_STEP, atol=1e-6, rtol=0)
            ):
                raise ValueError(f"{path}: expected the PanoBench-nuScenes vs_0.2 grid")
            packed_mask = data["valid_mask"]
            occupancy = data["occupancy"]

        size = prod(self.src_shape)
        if packed_mask.dtype != np.uint8 or packed_mask.size != (size + 7) // 8:
            raise ValueError(f"{path}: valid_mask must pack one bit per source voxel")
        mask = np.unpackbits(packed_mask, count=size).reshape(self.src_shape).view(np.bool_)

        if occupancy.ndim != 2 or occupancy.shape[1] != 4 or occupancy.dtype.kind not in "iu":
            raise ValueError(f"{path}: occupancy must contain integer (x, y, z, panoptic_id) rows")
        coordinates = occupancy[:, :3]
        semantic_ids = occupancy[:, 3] // 1000
        if np.any((coordinates < 0) | (coordinates >= self.src_shape)) or np.any(
            (semantic_ids < 0) | (semantic_ids >= self.NUM_CLASSES)
        ):
            raise ValueError(f"{path}: occupancy has out-of-range voxel indices or classes")
        if self._class_lookup is not None:
            semantic_ids = self._class_lookup[semantic_ids]
        semantics = np.zeros(self.src_shape, dtype=np.uint8)  # Unlisted voxels are free where valid.
        semantics[tuple(coordinates.T)] = semantic_ids
        return semantics, mask

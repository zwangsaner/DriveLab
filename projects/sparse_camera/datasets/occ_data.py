# Copyright (c) OpenMMLab. All rights reserved.
"""PanoBench labels cropped directly in keyframe ego coordinates."""

from math import prod
from pathlib import Path

import numpy as np
import torch
from mmcv.transforms import BaseTransform


class LoadPanoBenchNuScenes(BaseTransform):
    """Read only the supervised window from the aligned 0.2 m source grid."""

    SOURCE_RANGE = (-40.0, -40.0, -2.0, 40.0, 40.0, 4.4)
    SOURCE_STEP = 0.2
    NUM_CLASSES = 17
    src_shape = (400, 400, 32)

    def __init__(self, occ_root, roi_xy, z_range, num_z, output_resolution, class_groups):
        self.occ_root = Path(occ_root)
        self._scenes = None
        self.output_grid_range = (*roi_xy[:2], z_range[0], *roi_xy[2:], z_range[1])
        source_origin = np.asarray(self.SOURCE_RANGE[:3])
        edges = (np.asarray(self.output_grid_range).reshape(2, 3) - source_origin) / self.SOURCE_STEP
        if not np.isclose(output_resolution, self.SOURCE_STEP) or not np.allclose(
            edges, edges.round(), atol=1e-6, rtol=0
        ):
            raise ValueError("The OCC window must align with PanoBench 0.2 m voxels.")
        self.start, self.stop = edges.round().astype(np.int64).reshape(2, 3)
        self.shape = tuple(map(int, self.stop - self.start))
        if (
            min(self.shape) <= 0
            or self.shape[2] != num_z
            or (self.start < 0).any()
            or (self.stop > self.src_shape).any()
        ):
            raise ValueError("OCC bounds or num_z disagree with the source volume.")
        self.axes = tuple(
            lo + (np.arange(n) + 0.5) * self.SOURCE_STEP for lo, n in zip(self.output_grid_range[:3], self.shape)
        )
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

        # Z is contiguous and byte-aligned. Unpack visibility only for the requested XY window.
        x, y, z = (slice(lo, hi) for lo, hi in zip(self.start, self.stop))
        packed = packed_mask.reshape(*self.src_shape[:2], self.src_shape[2] // 8)
        valid = np.unpackbits(packed[x, y], axis=-1)[:, :, z].view(np.bool_)
        if occupancy.ndim != 2 or occupancy.shape[1] != 4 or occupancy.dtype.kind not in "iu":
            raise ValueError(f"{path}: expected integer (x, y, z, panoptic_id) rows")
        coords = occupancy[:, :3]
        classes = occupancy[:, 3] // 1000
        if (
            (coords < 0).any()
            or (coords >= self.src_shape).any()
            or (classes < 0).any()
            or (classes >= self.NUM_CLASSES).any()
        ):
            raise ValueError(f"{path}: invalid voxel indices or classes")
        inside = ((coords >= self.start) & (coords < self.stop)).all(1)
        local = coords[inside].astype(np.int64) - self.start
        classes = classes[inside]
        if self._class_lookup is not None:
            classes = self._class_lookup[classes]
        labels = np.zeros(self.shape, dtype=np.uint8)
        labels[tuple(local.T)] = classes
        labels[~valid] = 255
        return torch.from_numpy(labels)

    def annotations(self, sample):
        # Image-only augmentation leaves these labels in the keyframe ego frame.
        for key in ("bev2ego", "lidar_aug_matrix"):
            if key in sample and not np.allclose(sample[key], np.eye(4)):
                raise ValueError("Sparse PanoBench supervision expects unaugmented keyframe ego coordinates.")
        return self._read_labels(self._label_path(sample))

    def transform(self, results):
        results["gt_occ_semantics"] = self.annotations(results)
        return results

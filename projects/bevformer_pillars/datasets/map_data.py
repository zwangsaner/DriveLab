# Copyright (c) OpenMMLab. All rights reserved.
import cv2
import numpy as np
from mmengine.registry import TRANSFORMS

from drivelab.datasets.nuscenes import LoadNuScenesMapVectors as BaseMapVectors
from drivelab.datasets.nuscenes import PackMapDetInputs
from drivelab.geometry.vectors import MAP_CLASSES, resample_line

from ..geometry.grid import cell_indices, metric_axis

__all__ = ["MAP_CLASSES", "LoadNuScenesMapVectors", "PackMapDetInputs", "resample_line"]

TRANSFORMS.register_module(module=PackMapDetInputs)


@TRANSFORMS.register_module()
class LoadNuScenesMapVectors(BaseMapVectors):
    """Optionally rasterize the original clipped curves for BEV segmentation."""

    def __init__(self, data_root, point_cloud_range, num_points=20, version="v1.0-trainval",
                 bev_grid_range=None, bev_shape=None):
        super().__init__(data_root, point_cloud_range, num_points, version)
        self.bev_grid_range = bev_grid_range
        self.bev_shape = bev_shape

    def annotations(self, sample):
        lines = list(self.clipped_lines(sample))
        vectors = self.encode_vectors(lines)
        if self.bev_shape is None:
            return vectors, None
        nx, ny = self.bev_shape
        mask = np.zeros((ny, nx), dtype=np.uint8)
        bounds = np.asarray(self.bev_grid_range)
        edges = [metric_axis(bounds[i], n, upper=bounds[i + 3]) for i, n in enumerate((nx, ny))]
        for _, vertices in lines:
            # Preserve every vertex before resampling. OpenCV clips the upper edge.
            pixels = cell_indices(vertices.astype(np.float32), edges)
            cv2.polylines(mask, [pixels.astype(np.int32)], False, 1, 1)
        return vectors, mask

    def transform(self, results):
        results["gt_map_vectors"], results["gt_map_mask"] = self.annotations(results)
        return results

# Copyright (c) OpenMMLab. All rights reserved.
from copy import copy

import numpy as np
import torch

from mmdet3d.evaluation.metrics import NuScenesMetric
from mmdet3d.registry import METRICS


@METRICS.register_module()
class EgoNuScenesMetric(NuScenesMetric):
    """Export key-ego boxes via the official nuScenes formatter and filters."""

    def process(self, data_batch, data_samples):
        start = len(self.results)
        super().process(data_batch, data_samples)
        for sample, result in zip(data_samples, self.results[start:]):
            result["bev2ego"] = sample["bev2ego"]
            if "lidar_aug_matrix" in sample:
                result["lidar_aug_matrix"] = sample["lidar_aug_matrix"]

    @staticmethod
    def _world_aligned_boxes(boxes, bev2global, aug, origin):
        """Express boxes in global axes relative to the sample's ego origin."""
        aug2global = bev2global @ np.linalg.inv(aug)
        values = boxes.tensor.double().clone()
        values[:, :3] = boxes.gravity_center.double() @ values.new_tensor(
            aug2global[:3, :3]
        ).T + values.new_tensor(aug2global[:3, 3] - origin)
        # BEV augmentation has a single uniform scale, including height.
        values[:, 3:6] /= np.linalg.norm(aug[:3, 2])
        values[:, 2] -= 0.5 * values[:, 5]
        # Target yaw and velocity are projections of global horizontal vectors
        # into augmented ego XY. Invert that projection even on banked roads.
        to_world_xy = values.new_tensor(
            np.linalg.inv(bev2global[:2, :2] @ aug[:2, :2].T)
        )
        yaw = boxes.yaw.double()
        heading = torch.stack((yaw.cos(), yaw.sin()), dim=1) @ to_world_xy
        values[:, 6] = torch.atan2(heading[:, 1], heading[:, 0])
        if boxes.box_dim >= 9:
            values[:, 7:9] = boxes.tensor[:, 7:9].double() @ to_world_xy
        return boxes.new_box(values)

    def format_results(self, results, classes, jsonfile_prefix=None):
        formatter = copy(self)
        formatter.data_infos = {}
        prepared = []
        for result in results:
            index = result["sample_idx"]
            info = self.data_infos[index]
            ego2global = np.asarray(info["ego2global"], dtype=np.float64)
            aug = np.asarray(
                result.get("lidar_aug_matrix", np.eye(4)), dtype=np.float64
            )
            pred = copy(result["pred_instances_3d"])
            pred["bboxes_3d"] = self._world_aligned_boxes(
                pred["bboxes_3d"],
                ego2global @ result["bev2ego"],
                aug,
                ego2global[:3, 3],
            )
            prepared.append(dict(result, pred_instances_3d=pred))
            # The stock formatter filters by class radius in the true LiDAR-time
            # ego frame before rotating to global and assigning attributes.
            aligned2ego = np.eye(4)
            aligned2ego[:3, :3] = np.linalg.inv(ego2global[:3, :3])
            formatter.data_infos[index] = dict(
                info, lidar_points=dict(lidar2ego=aligned2ego)
            )
        return NuScenesMetric.format_results(
            formatter, prepared, classes, jsonfile_prefix
        )

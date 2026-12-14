# Copyright (c) OpenMMLab. All rights reserved.
import numpy as np
from mmcv.transforms import BaseTransform

from drivelab.geometry.frames import boxes_to_ego, keyframe_lidar2ego


class ToKeyEgo(BaseTransform):
    """Express network inputs in the vehicle frame at the LIDAR_TOP keyframe."""

    _boxes = staticmethod(boxes_to_ego)

    def transform(self, results):
        # The stock multimodal packer only checks nested LiDAR metadata when
        # camera metadata is absent.
        if "lidar2ego" not in results:
            results["lidar2ego"] = results["lidar_points"]["lidar2ego"]
        lidar2ego = keyframe_lidar2ego(results)
        results["bev_frame"] = "ego"
        results["bev_reference_sensor"] = "LIDAR_TOP"
        results["bev2ego"] = np.eye(4, dtype=np.float64)
        if "lidar2img" in results:
            # Each v2 projection already accounts for its camera's exposure time.
            results["ego2img"] = (results["lidar2img"] @ np.linalg.inv(lidar2ego)).astype(np.float32)
        if "points" in results:
            xyz = results["points"].tensor[:, :3]
            pose = xyz.new_tensor(lidar2ego)
            xyz[:] = xyz @ pose[:3, :3].T + pose[:3, 3]
        for record in (results, results.get("eval_ann_info") or {}):
            if "gt_bboxes_3d" in record:
                ego2global = np.asarray(results["ego2global"], dtype=np.float64)
                record["gt_bboxes_3d"] = self._boxes(record["gt_bboxes_3d"], lidar2ego, ego2global)
        return results

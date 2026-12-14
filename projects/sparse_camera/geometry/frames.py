# Copyright (c) OpenMMLab. All rights reserved.
import numpy as np


def keyframe_lidar2ego(sample):
    """Pose of LIDAR_TOP in the vehicle at the LiDAR acquisition time."""
    record = sample if "lidar2ego" in sample else sample["lidar_points"]
    return np.asarray(record["lidar2ego"], dtype=np.float64)


def keyframe_bev2ego(sample):
    """Map unaugmented BEV to the nuScenes sample's LiDAR-time ego frame."""
    if sample.get("bev_frame") == "ego" or "bev2ego" in sample:
        return np.asarray(sample["bev2ego"], dtype=np.float64)
    return keyframe_lidar2ego(sample)

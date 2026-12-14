# Copyright (c) OpenMMLab. All rights reserved.
import numpy as np
import torch


def keyframe_lidar2ego(sample):
    """Pose of LIDAR_TOP in the vehicle at the LiDAR acquisition time."""
    record = sample if "lidar2ego" in sample else sample["lidar_points"]
    return np.asarray(record["lidar2ego"], dtype=np.float64)


def keyframe_bev2ego(sample):
    """Map unaugmented BEV to the nuScenes sample's LiDAR-time ego frame."""
    if sample.get("bev_frame") == "ego" or "bev2ego" in sample:
        return np.asarray(sample["bev2ego"], dtype=np.float64)
    return keyframe_lidar2ego(sample)


def boxes_to_ego(boxes, lidar2ego, ego2global):
    # MMDetection3D stores boxes by bottom centre.
    values = boxes.tensor.clone()
    pose = values.new_tensor(lidar2ego)
    values[:, :3] = boxes.gravity_center @ pose[:3, :3].T + pose[:3, 3]
    values[:, 2] -= values[:, 5] * 0.5
    # nuScenes annotations are upright in the global frame. The v2
    # converter stores Quaternion.yaw_pitch_roll[0] in the tilted LiDAR
    # frame, equal to global yaw minus the LiDAR's global forward bearing.
    lidar2global = ego2global @ lidar2ego
    global_yaw = boxes.yaw + np.arctan2(lidar2global[1, 0], lidar2global[0, 0])
    global_heading = torch.stack((global_yaw.cos(), global_yaw.sin()), dim=1)
    heading = global_heading @ values.new_tensor(ego2global[:2, :2])
    values[:, 6] = torch.atan2(heading[:, 1], heading[:, 0])
    if boxes.box_dim >= 9:
        # v2 stores the LiDAR XY projection of a global horizontal
        # velocity. Recover its two global components before reprojecting.
        velocity_map = np.linalg.solve(lidar2global[:2, :2], ego2global[:2, :2])
        values[:, 7:9] = boxes.tensor[:, 7:9] @ values.new_tensor(velocity_map)
    return boxes.new_box(values)

# Copyright (c) OpenMMLab. All rights reserved.
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from mmengine.dataset import Compose
from pyquaternion import Quaternion
from scipy.spatial.transform import Rotation

from mmdet3d.evaluation.metrics import NuScenesMetric
from mmdet3d.structures import LiDARInstance3DBoxes, LiDARPoints
from projects.bevformer_pillars.datasets.transforms import RandomLateralFlip, ToKeyEgo
from projects.bevformer_pillars.evaluation.detection_metric import EgoNuScenesMetric
from projects.bevformer_pillars.models.encoders.view_transform import (
    project_reference_points,
)


def pose(yaw, xyz, pitch=0):
    result = np.eye(4)
    result[:3, :3] = Rotation.from_euler("ZY", [yaw, pitch]).as_matrix()
    result[:3, 3] = xyz
    return result


def test_key_ego_preserves_world_positions_and_each_camera_projection():
    sample_to_world = pose(0.25, (101, 202, 3), 0.08)
    lidar_to_sample = pose(-1.55, (0.9, 0.15, 1.85), 0.06)
    lidar_to_world = sample_to_world @ lidar_to_sample
    # Camera optical axes (right, down, forward) in vehicle coordinates.
    camera_to_ego = np.array(
        [[0, 0, 1, 1.0], [-1, 0, 0, 0.4], [0, -1, 0, 1.5], [0, 0, 0, 1]]
    )
    camera_poses = [
        pose(0.22, (100.8, 202.1, 3), 0.07) @ camera_to_ego,
        pose(0.20, (100.5, 202.1, 3.05), 0.03) @ camera_to_ego,
    ]
    intrinsics = np.array([[50, 0, 80], [0, 50, 48], [0, 0, 1]])
    cameras = {}
    projections = []
    for name, cam_to_world in zip(("CAM_FRONT", "CAM_FRONT_LEFT"), camera_poses):
        lidar_to_cam = np.linalg.solve(cam_to_world, lidar_to_world)
        cameras[name] = dict(cam2ego=camera_to_ego, lidar2cam=lidar_to_cam)
        projections.append(intrinsics @ lidar_to_cam[:3])
    world_point = sample_to_world @ [10.2, 1.5, 0.9, 1]
    raw = np.linalg.solve(lidar_to_world, world_point)[:3]
    world_orientation = Rotation.from_euler("z", 2.8).as_matrix()
    world_velocity = np.array([3.0, -1.0, 0.0])
    # Reproduce the two fields actually written by the nuScenes v2 converter.
    raw_yaw = Quaternion(
        matrix=lidar_to_world[:3, :3].T @ world_orientation
    ).yaw_pitch_roll[0]
    raw_velocity = (lidar_to_world[:3, :3].T @ world_velocity)[:2]
    boxes = LiDARInstance3DBoxes(
        [[*raw, 4, 2, 1.5, raw_yaw, *raw_velocity]], box_dim=9, origin=(0.5, 0.5, 0.5)
    )
    sample = dict(
        images=cameras,
        lidar2ego=lidar_to_sample,
        ego2global=sample_to_world,
        lidar2img=np.stack(projections),
        points=LiDARPoints([[*raw, 0.8, -0.15]], points_dim=5),
        gt_bboxes_3d=boxes,
        eval_ann_info=dict(gt_bboxes_3d=boxes),
    )
    converted = ToKeyEgo()(sample)
    assert converted["bev_reference_sensor"] == "LIDAR_TOP"
    assert converted["bev_frame"] == "ego"
    np.testing.assert_array_equal(converted["bev2ego"], np.eye(4))
    np.testing.assert_allclose(
        converted["points"].tensor[0], [10.2, 1.5, 0.9, 0.8, -0.15], atol=2e-6
    )
    heading = sample_to_world[:3, :3].T @ world_orientation[:, 0]
    ref_velocity = (sample_to_world[:3, :3].T @ world_velocity)[:2]
    for box in (converted["gt_bboxes_3d"], converted["eval_ann_info"]["gt_bboxes_3d"]):
        np.testing.assert_allclose(box.gravity_center[0], [10.2, 1.5, 0.9], atol=2e-6)
        np.testing.assert_allclose(
            box.tensor[0, 3:7],
            [4, 2, 1.5, np.arctan2(heading[1], heading[0])],
            atol=1e-6,
        )
        np.testing.assert_allclose(box.tensor[0, 7:9], ref_velocity, atol=1e-6)
    converted = RandomLateralFlip(prob=1)(converted)
    np.testing.assert_allclose(
        converted["points"].tensor[0, :3], [10.2, -1.5, 0.9], atol=2e-6
    )
    np.testing.assert_allclose(
        converted["gt_bboxes_3d"].gravity_center[0], [10.2, -1.5, 0.9], atol=2e-6
    )
    np.testing.assert_array_equal(converted["lidar_aug_matrix"], np.diag([1, -1, 1, 1]))
    image_aug = np.stack([np.eye(4), np.eye(4)])
    image_aug[:, :2, :2] *= 0.5
    image_aug[:, :2, 3] = [-4.25, -2.25]
    image_aug[1, 0] = -image_aug[1, 0]
    image_aug[1, 0, 3] += 79
    converted.update(img_aug_matrix=image_aug, view_shapes=[(48, 80)] * 2)
    refs = torch.tensor([[[10.2, -1.5, 0.9, 1.0]]])
    uv, seen, _ = project_reference_points(refs, [converted], (48, 80))
    assert seen.all()
    for i, cam_to_world in enumerate(camera_poses):
        pixels = intrinsics @ np.linalg.solve(cam_to_world, world_point)[:3]
        pixel = image_aug[i, :2, :2] @ (pixels[:2] / pixels[2]) + image_aug[i, :2, 3]
        np.testing.assert_allclose(
            uv[0, i, 0, 0].numpy() * [80, 48] - 0.5, pixel, atol=1e-5
        )


@pytest.mark.parametrize("with_images", [False, True])
def test_stock_packer_uses_vehicle_origin_and_lidar_pose(cfg, with_images):
    lidar2ego = pose(-1.57, (0.9, 0.15, 1.85))
    sample = dict(
        lidar_points=dict(lidar2ego=lidar2ego),
        points=LiDARPoints([[0, 0, 0, 0.8]], points_dim=4),
    )
    if with_images:
        sample.update(images={"front": {}, "back": {}}, img=[np.zeros((2, 3, 3), dtype=np.uint8)] * 2)
    packed = Compose([cfg.to_key_ego, cfg.test_pipeline[-1]])(sample)
    np.testing.assert_allclose(packed["inputs"]["points"][0], [0.9, 0.15, 1.85, 0.8])
    metadata = packed["data_samples"].metainfo
    np.testing.assert_array_equal(metadata["lidar2ego"], lidar2ego)
    np.testing.assert_array_equal(metadata["bev2ego"], np.eye(4))


@pytest.mark.parametrize("augmented", [False, True])
@pytest.mark.parametrize("offset_frame", [False, True])
def test_detection_json_maps_key_ego_to_global_once(tmp_path, augmented, offset_frame, monkeypatch):
    sample_to_world = pose(0.2, (102, 201, 3), -0.12)
    key_to_world = (
        pose(0.17, (101.6, 200.9, 3.02), 0.16) if offset_frame else sample_to_world
    )
    lidar_to_sample = pose(-1.57, (1.0, 0.1, 1.8))
    metric = EgoNuScenesMetric(data_root=str(tmp_path), ann_file="unused.pkl")
    metric.data_infos = [
        dict(
            token="frame",
            ego2global=sample_to_world,
            lidar_points=dict(lidar2ego=lidar_to_sample),
        )
    ]
    aug = np.eye(4)
    if augmented:
        aug = pose(0.4, (0.7, 0.1, 0.2)) @ np.diag([0.9, -0.9, 0.9, 1])
    world_orientation = Rotation.from_euler("z", 0.65).as_matrix()
    world_velocity = np.array([3.0, -1.0, 0.0])
    rot = aug[:3, :3] @ key_to_world[:3, :3].T
    heading = rot @ world_orientation[:, 0]
    velocity = rot @ world_velocity
    centers = [(aug @ [11, 2, 0.4, 1])[:3]]
    # The class radius is measured in the LiDAR-time ego XY plane. On this
    # slope, the two boxes fall on opposite sides if tested in global XY.
    for sample_center in ([49.98, 0, -4, 1], [50.02, 0, 4, 1]):
        key_center = np.linalg.solve(key_to_world, sample_to_world @ sample_center)
        centers.append((aug @ key_center)[:3])
    dimensions = np.array([4, 2, 1.6]) * np.linalg.norm(aug[:3, 2])
    boxes = LiDARInstance3DBoxes(
        [
            [*center, *dimensions, np.arctan2(heading[1], heading[0]), *velocity[:2]]
            for center in centers
        ],
        box_dim=9,
        origin=(0.5, 0.5, 0.5),
    )
    original = boxes.tensor.clone()
    pred = dict(
        bboxes_3d=boxes,
        labels_3d=torch.tensor([0, 0, 0]),
        scores_3d=torch.tensor([0.9, 0.8, 0.7]),
    )
    metric.process(
        None,
        [
            dict(
                pred_instances_3d=pred,
                pred_instances={},
                sample_idx=0,
                bev2ego=np.linalg.solve(sample_to_world, key_to_world),
                lidar_aug_matrix=aug,
            )
        ],
    )
    files, _ = metric.format_results(metric.results, ["car"], str(tmp_path))
    with monkeypatch.context() as patch:
        patch.setattr(EgoNuScenesMetric, "_format_lidar_bbox", NuScenesMetric._format_lidar_bbox)
        reference, _ = metric.format_results(metric.results, ["car"], str(tmp_path / "upstream"))
    assert Path(files["pred_instances_3d"]).read_bytes() == Path(reference["pred_instances_3d"]).read_bytes()
    with open(files["pred_instances_3d"]) as handle:
        result, in_range = json.load(handle)["results"]["frame"]
    assert in_range["detection_score"] == pytest.approx(0.8)
    np.testing.assert_allclose(
        result["translation"], (key_to_world @ [11, 2, 0.4, 1])[:3], atol=1e-6
    )
    np.testing.assert_allclose(result["size"], [2, 4, 1.6])
    np.testing.assert_allclose(result["velocity"], world_velocity[:2], atol=1e-6)
    orientation = Rotation.from_quat(np.roll(result["rotation"], -1)).as_matrix()
    np.testing.assert_allclose(orientation, world_orientation, atol=1e-6)
    torch.testing.assert_close(boxes.tensor, original)
    np.testing.assert_array_equal(
        metric.data_infos[0]["lidar_points"]["lidar2ego"], lidar_to_sample
    )

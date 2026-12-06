# Copyright (c) OpenMMLab. All rights reserved.
from io import BytesIO

import numpy as np
import torch
from mmcv import impad
from mmcv.transforms import BaseTransform
from mmengine.fileio import get
from mmengine.registry import TRANSFORMS
from PIL import Image, ImageEnhance

from mmdet3d.datasets.transforms import GlobalRotScaleTrans, LoadPointsFromMultiSweeps

from ..geometry.frames import keyframe_lidar2ego


@TRANSFORMS.register_module()
class LoadAlignedLidarSweeps(LoadPointsFromMultiSweeps):
    """Merge nuScenes sweeps into the keyframe using the v2 lidar2sensor pose."""

    def transform(self, results):
        sweeps = results.get("lidar_sweeps") or []
        keyframe = results["points"]
        keyframe.tensor[:, 4] = 0
        frames = [keyframe]
        if not sweeps and self.pad_empty_sweeps:
            padding = self._remove_close(keyframe) if self.remove_close else keyframe
            frames.extend([padding] * self.sweeps_num)
        key_to_global = None
        count = min(self.sweeps_num, len(sweeps))
        if self.test_mode:
            sweeps = sorted(sweeps, key=lambda s: s["timestamp"], reverse=True)[:count]
        elif count < len(sweeps):
            indices = np.random.choice(len(sweeps), count, replace=False)
            sweeps = [sweeps[i] for i in indices]
        for sweep in sweeps:
            lidar = sweep["lidar_points"]
            points = self._load_points(lidar["lidar_path"]).reshape(-1, self.load_dim).copy()
            if self.remove_close:
                points = self._remove_close(points)
            # Column vectors satisfy p_sweep = R @ p_key + t. For row
            # vectors the inverse is (p_sweep - t) @ R.
            if lidar.get("lidar2sensor") is not None:
                pose = np.asarray(lidar["lidar2sensor"], dtype=np.float64)
            else:
                # Earlier infos contain the two acquisition poses.
                if key_to_global is None:
                    key_to_global = np.asarray(results["ego2global"], dtype=np.float64) @ np.asarray(
                        results["lidar_points"]["lidar2ego"]
                    )
                sweep_to_global = np.asarray(sweep["ego2global"], dtype=np.float64) @ np.asarray(lidar["lidar2ego"])
                pose = np.linalg.solve(sweep_to_global, key_to_global)
            points[:, :3] = (points[:, :3] - pose[:3, 3]) @ pose[:3, :3]
            points[:, 4] = results["timestamp"] - sweep["timestamp"]
            frames.append(keyframe.new_point(points))
        results["points"] = keyframe.cat(frames)[:, self.use_dim]
        return results


@TRANSFORMS.register_module()
class ToKeyEgo(BaseTransform):
    """Express network inputs in the vehicle frame at the LIDAR_TOP keyframe."""

    @staticmethod
    def _boxes(boxes, lidar2ego, ego2global):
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


def _select_points(results, keep):
    results["points"] = results["points"][keep]
    indices = keep.cpu().numpy() if isinstance(keep, torch.Tensor) else keep
    for key in ("pts_instance_mask", "pts_semantic_mask"):
        if results.get(key) is not None:
            results[key] = results[key][indices]


@TRANSFORMS.register_module()
class FilterLidarRange(BaseTransform):
    """Keep points and optional box gravity centres in the half-open BEV range."""

    def __init__(self, point_cloud_range, box_point_cloud_range=None):
        self.bounds = tuple(point_cloud_range)
        self.box_bounds = self.bounds if box_point_cloud_range is None else tuple(box_point_cloud_range)

    def transform(self, results):
        points = results["points"]
        bounds = points.tensor.new_tensor(self.bounds, dtype=torch.float64)
        xyz = points.tensor[:, :3]
        keep = ((xyz >= bounds[:3]) & (xyz < bounds[3:])).all(dim=1)
        _select_points(results, keep)

        if "gt_bboxes_3d" in results:
            boxes = results["gt_bboxes_3d"]
            xyz = boxes.gravity_center
            box_bounds = xyz.new_tensor(self.box_bounds, dtype=torch.float64)
            keep = ((xyz >= box_bounds[:3]) & (xyz < box_bounds[3:])).all(dim=1)
            boxes = boxes[keep]
            boxes.limit_yaw(offset=0.5, period=2 * np.pi)
            results["gt_bboxes_3d"] = boxes
            if results.get("gt_labels_3d") is not None:
                results["gt_labels_3d"] = results["gt_labels_3d"][keep.cpu().numpy()]
        return results


# Adapted from the MMDetection3D v1.4.0 BEVFusion project. See bevformer_pillars/NOTICE.
# modify from https://github.com/mit-han-lab/bevfusion
@TRANSFORMS.register_module()
class BEVFusionGlobalRotScaleTrans(GlobalRotScaleTrans):
    """Rotate, translate and scale the points and boxes in that order."""

    def transform(self, input_dict: dict) -> dict:
        if "transformation_3d_flow" not in input_dict:
            input_dict["transformation_3d_flow"] = []

        self._rot_bbox_points(input_dict)

        if "pcd_scale_factor" not in input_dict:
            self._random_scale(input_dict)
        self._trans_bbox_points(input_dict)
        self._scale_bbox_points(input_dict)

        input_dict["transformation_3d_flow"].extend(["R", "T", "S"])

        lidar_augs = np.eye(4)
        lidar_augs[:3, :3] = input_dict["pcd_rotation"].T * input_dict["pcd_scale_factor"]
        lidar_augs[:3, 3] = input_dict["pcd_trans"] * input_dict["pcd_scale_factor"]

        if "lidar_aug_matrix" not in input_dict:
            input_dict["lidar_aug_matrix"] = np.eye(4)
        input_dict["lidar_aug_matrix"] = lidar_augs @ input_dict["lidar_aug_matrix"]

        return input_dict


@TRANSFORMS.register_module()
class RandomLateralFlip(BaseTransform):
    """Mirror the lateral axis in the frame occupied by the BEV."""

    def __init__(self, prob=0.5):
        if not 0 <= prob <= 1:
            raise ValueError("Expected lateral flip probability in [0, 1].")
        self.prob = prob

    def transform(self, results):
        if np.random.rand() < self.prob:
            ego = results.get("bev_frame") == "ego"
            for key in ("points", "gt_bboxes_3d"):
                if key in results:
                    results[key].flip("horizontal" if ego else "vertical")
            matrix = results.get("lidar_aug_matrix", np.eye(4)).copy()
            matrix[1 if ego else 0] *= -1
            results["lidar_aug_matrix"] = matrix
        return results


@TRANSFORMS.register_module()
class RandomPointThinning(BaseTransform):
    """Drop a random fraction of returns while preserving surviving coordinates."""

    def __init__(self, max_drop=0.1):
        if not 0 <= max_drop < 1:
            raise ValueError("max_drop must be in [0, 1).")
        self.max_drop = max_drop

    def transform(self, results):
        points = results["points"]
        if self.max_drop and len(points):
            fraction = np.random.uniform(0, self.max_drop)
            _select_points(results, np.random.random(len(points)) >= fraction)
        return results


@TRANSFORMS.register_module()
class LoadFullFrameMultiViewImages(BaseTransform):
    """Load full keyframe images in a fixed camera order."""

    def __init__(
        self,
        cameras,
        scale=0.48,
        flip_prob=0.0,
        backend_args=None,
        scale_range=None,
        color_jitter=None,
    ):
        if scale <= 0 or not 0 <= flip_prob <= 1:
            raise ValueError("Expected scale > 0 and flip_prob in [0, 1].")
        self.cameras = tuple(cameras)
        self.scale = scale
        self.flip_prob = flip_prob
        self.backend_args = backend_args
        if scale_range is not None and not (0 < scale_range[0] <= scale_range[1]):
            raise ValueError("Expected a positive ordered scale range.")
        if color_jitter is not None and (len(color_jitter) != 3 or any(not 0 <= s <= 1 for s in color_jitter)):
            raise ValueError("Expected brightness, contrast and saturation strengths in [0, 1].")
        self.scale_range = scale_range
        self.color_jitter = color_jitter

    def _view_geometry(self, source_size, scale):
        return tuple(max(1, round(length * scale)) for length in source_size), None

    @staticmethod
    def _resize_view(image, resize_size, crop_box):
        resample = Image.Resampling.BILINEAR
        if crop_box is None:
            return image.resize(resize_size, resample)
        step_x, remainder_x = divmod(image.width, resize_size[0])
        step_y, remainder_y = divmod(image.height, resize_size[1])
        if remainder_x or remainder_y:
            return image.resize(resize_size, resample).crop(crop_box)

        # An integer reduction keeps the same pixel centres and filter support.
        left, top, right, bottom = crop_box
        return image.resize(
            (right - left, bottom - top),
            resample,
            box=(left * step_x, top * step_y, right * step_x, bottom * step_y),
        )

    def transform(self, results):
        images, paths, projections, affines, view_shapes = [], [], [], [], []
        scale = self.scale if self.scale_range is None else np.random.uniform(*self.scale_range)
        color_factors = (
            [] if self.color_jitter is None else [np.random.uniform(1 - s, 1 + s) for s in self.color_jitter]
        )
        for camera in self.cameras:
            info = results["images"][camera]
            path = info["img_path"]
            with Image.open(BytesIO(get(path, backend_args=self.backend_args))) as src:
                width, height = src.size
                resize_size, crop_box = self._view_geometry(src.size, scale)
                img = self._resize_view(src.convert("RGB"), resize_size, crop_box)
            # PIL resamples pixel centres: u' = sx * (u + 0.5) - 0.5.
            sx, sy = resize_size[0] / width, resize_size[1] / height
            affine = np.eye(4, dtype=np.float32)
            affine[0, 0], affine[1, 1] = sx, sy
            affine[0, 3], affine[1, 3] = (sx - 1) / 2, (sy - 1) / 2
            if crop_box is not None:
                affine[:2, 3] -= crop_box[:2]
            w, h = img.size
            for enhance, factor in zip(
                (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color),
                color_factors,
            ):
                img = enhance(img).enhance(factor)

            if self.flip_prob and np.random.rand() < self.flip_prob:
                img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                affine[0, 0] = -sx
                affine[0, 3] = w - 1 - affine[0, 3]

            intrinsics = np.asarray(info["cam2img"], dtype=np.float32)[:3]
            extrinsics = np.asarray(info["lidar2cam"], dtype=np.float32)
            projections.append(intrinsics @ extrinsics[: intrinsics.shape[1]])
            paths.append(path)
            images.append(np.array(img))
            affines.append(affine)
            view_shapes.append((h, w))

        # Only variable-sized full-frame views need padding before stacking.
        max_h, max_w = np.max(view_shapes, axis=0)
        results["img"] = [
            img if (h, w) == (max_h, max_w) else impad(img, shape=(max_h, max_w))
            for img, (h, w) in zip(images, view_shapes)
        ]
        results.update(
            img_path=paths,
            img_shape=(max_h, max_w),
            num_views=len(images),
            view_shapes=np.asarray(view_shapes),
            lidar2img=np.stack(projections),
            img_aug_matrix=np.stack(affines),
        )
        results.setdefault("lidar_aug_matrix", np.eye(4, dtype=np.float32))
        return results


@TRANSFORMS.register_module()
class LoadCroppedMultiViewImages(LoadFullFrameMultiViewImages):
    """Load a fixed crop defined in resized full-frame coordinates.

    Sizes are (width, height). The vertical crop is centred by default.
    With keep_bottom=True the entire excess height is removed from the top.
    """

    def __init__(
        self,
        cameras,
        resize_size,
        crop_size,
        flip_prob=0.0,
        backend_args=None,
        color_jitter=None,
        keep_bottom=False,
    ):
        super().__init__(
            cameras,
            flip_prob=flip_prob,
            backend_args=backend_args,
            color_jitter=color_jitter,
        )
        for size in (resize_size, crop_size):
            if len(size) != 2 or any(not isinstance(n, (int, np.integer)) or n < 1 for n in size):
                raise ValueError("Expected positive integer (width, height) sizes.")
        if any(c > r for c, r in zip(crop_size, resize_size)):
            raise ValueError("crop_size must fit inside resize_size.")
        self.resize_size = tuple(resize_size)
        left = (resize_size[0] - crop_size[0]) // 2
        excess_height = resize_size[1] - crop_size[1]
        top = excess_height if keep_bottom else excess_height // 2
        self.crop_box = (left, top, left + crop_size[0], top + crop_size[1])

    def _view_geometry(self, source_size, scale):
        return self.resize_size, self.crop_box

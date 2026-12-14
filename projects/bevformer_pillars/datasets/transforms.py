# Copyright (c) OpenMMLab. All rights reserved.
from io import BytesIO

import numpy as np
import torch
from mmcv import impad
from mmcv.transforms import BaseTransform, Compose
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


# Adapted from the MMDetection3D v1.4.0 BEVFusion project. See projects/bevformer_pillars/NOTICE.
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
class LoadMultiViewImages(BaseTransform):
    """Load unpadded RGB Pillow images and calibration in configuration order."""

    def __init__(self, cameras, backend_args=None):
        self.cameras = tuple(cameras)
        self.backend_args = backend_args

    def transform(self, results):
        images, paths, projections = [], [], []
        for camera in self.cameras:
            info = results["images"][camera]
            path = info["img_path"]
            # Keep RGB decoding lazy so only the current camera needs a full-size buffer.
            image = Image.open(BytesIO(get(path, backend_args=self.backend_args)))
            images.append(image if image.mode == "RGB" else image.convert("RGB"))
            paths.append(path)
            intrinsics = np.asarray(info["cam2img"], dtype=np.float32)[:3]
            extrinsics = np.asarray(info["lidar2cam"], dtype=np.float32)
            projections.append(intrinsics @ extrinsics[: intrinsics.shape[1]])

        results.update(
            img=images,
            img_path=paths,
            num_views=len(images),
            lidar2img=np.stack(projections),
            img_aug_matrix=np.repeat(np.eye(4, dtype=np.float32)[None], len(images), axis=0),
        )
        results.setdefault("lidar_aug_matrix", np.eye(4, dtype=np.float32))
        return results


def _image_size(size):
    if len(size) != 2 or any(not isinstance(n, (int, np.integer)) or n < 1 for n in size):
        raise ValueError("Expected a positive integer (width, height) size.")
    return tuple(size)


def _resize_view(image, matrix, size, box=None):
    # PIL boxes use pixel edges. Compose the corresponding pixel-centre affine.
    left, top, right, bottom = box or (0, 0, *image.size)
    sx, sy = size[0] / (right - left), size[1] / (bottom - top)
    matrix[0] *= sx
    matrix[1] *= sy
    matrix[0, 3] += (0.5 - left) * sx - 0.5
    matrix[1, 3] += (0.5 - top) * sy - 0.5
    return image.resize(size, Image.Resampling.BILINEAR, box=box)


@TRANSFORMS.register_module()
class ResizeMultiViewImages(BaseTransform):
    """Resize to (width, height) or share one scale across all cameras."""

    def __init__(self, size=None, scale=None, scale_range=None):
        if sum(value is not None for value in (size, scale, scale_range)) != 1:
            raise ValueError("Specify one of size, scale or scale_range.")
        if scale is not None and scale <= 0:
            raise ValueError("Expected scale > 0.")
        if scale_range is not None and not (0 < scale_range[0] <= scale_range[1]):
            raise ValueError("Expected a positive ordered scale range.")
        self.size = _image_size(size) if size is not None else None
        self.scale = scale
        self.scale_range = scale_range

    def transform(self, results):
        scale = self.scale if self.scale_range is None else np.random.uniform(*self.scale_range)
        for i, image in enumerate(results["img"]):
            size = self.size or tuple(max(1, round(n * scale)) for n in image.size)
            results["img"][i] = _resize_view(image, results["img_aug_matrix"][i], size)
        return results


def _crop_box(source, size, keep_bottom):
    dx, dy = source[0] - size[0], source[1] - size[1]
    if dx < 0 or dy < 0:
        raise ValueError("The crop must fit inside the image.")
    left, top = dx // 2, dy if keep_bottom else dy // 2
    return left, top, left + size[0], top + size[1]


def _crop_view(image, matrix, box):
    matrix[:2, 3] -= box[:2]
    return image.crop(box)


@TRANSFORMS.register_module()
class CropMultiViewImages(BaseTransform):
    """Take a centred or bottom-aligned (width, height) crop without resampling."""

    def __init__(self, size, keep_bottom=False):
        self.size = _image_size(size)
        self.keep_bottom = keep_bottom

    def transform(self, results):
        for i, image in enumerate(results["img"]):
            box = _crop_box(image.size, self.size, self.keep_bottom)
            results["img"][i] = _crop_view(image, results["img_aug_matrix"][i], box)
        return results


@TRANSFORMS.register_module()
class ResizeCropMultiViewImages(BaseTransform):
    """Resample a fixed crop of the resized frame directly to the output size."""

    def __init__(self, resize_size, crop_size, keep_bottom=False, output_size=None):
        self.resize_size = _image_size(resize_size)
        self.crop_size = _image_size(crop_size)
        self.output_size = self.crop_size if output_size is None else _image_size(output_size)
        self.crop_box = _crop_box(self.resize_size, self.crop_size, keep_bottom)

    def transform(self, results):
        left, top, right, bottom = self.crop_box
        width, height = self.resize_size
        for i, image in enumerate(results["img"]):
            matrix = results["img_aug_matrix"][i]
            w, h = image.size
            # Noninteger reductions need the full resize to keep PIL's sampling phase.
            if self.output_size == self.crop_size and (w % width or h % height):
                resized = _resize_view(image, matrix, self.resize_size)
                results["img"][i] = _crop_view(resized, matrix, self.crop_box)
            else:
                dx, dy = w / width, h / height
                box = left * dx, top * dy, right * dx, bottom * dy
                results["img"][i] = _resize_view(image, matrix, self.output_size, box)
        return results


@TRANSFORMS.register_module()
class MultiViewColorJitter(BaseTransform):
    """Apply the same sampled brightness, contrast and saturation to every camera."""

    def __init__(self, brightness=0.0, contrast=0.0, saturation=0.0):
        self.strengths = (brightness, contrast, saturation)
        if any(not 0 <= s <= 1 for s in self.strengths):
            raise ValueError("Expected brightness, contrast and saturation strengths in [0, 1].")

    def transform(self, results):
        factors = [np.random.uniform(1 - s, 1 + s) for s in self.strengths]
        for i, image in enumerate(results["img"]):
            for enhance, factor in zip((ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color), factors):
                image = enhance(image).enhance(factor)
            results["img"][i] = image
        return results


@TRANSFORMS.register_module()
class RandomImageFlip(BaseTransform):
    """Flip each camera independently around the centre of its valid width."""

    def __init__(self, prob=0.5):
        if not 0 <= prob <= 1:
            raise ValueError("Expected prob in [0, 1].")
        self.prob = prob

    def transform(self, results):
        for i, image in enumerate(results["img"]):
            if self.prob and np.random.rand() < self.prob:
                results["img"][i] = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                matrix = results["img_aug_matrix"][i]
                matrix[0] *= -1
                matrix[0, 3] += image.width - 1
        return results


@TRANSFORMS.register_module()
class FormatMultiViewImages(BaseTransform):
    """Convert to arrays once, padding only after all per-camera transforms."""

    def transform(self, results):
        images = results["img"]
        shapes = np.asarray([(image.height, image.width) for image in images])
        canvas = tuple(shapes.max(axis=0))
        for i, image in enumerate(images):
            pixels = np.array(image)
            images[i] = pixels if pixels.shape[:2] == canvas else impad(pixels, shape=canvas)
        results.update(img_shape=canvas, view_shapes=shapes)
        return results


def _legacy_image_steps(cameras, backend_args, geometry, color_jitter, flip_prob):
    steps = [LoadMultiViewImages(cameras, backend_args), geometry]
    if color_jitter is not None:
        brightness, contrast, saturation = color_jitter
        steps.append(MultiViewColorJitter(brightness, contrast, saturation))
    if flip_prob:
        steps.append(RandomImageFlip(flip_prob))
    steps.append(FormatMultiViewImages())
    return steps


@TRANSFORMS.register_module()
class LoadFullFrameMultiViewImages(Compose):
    """Compatibility pipeline for saved full-frame configurations."""

    def __init__(self, cameras, scale=0.48, flip_prob=0.0, backend_args=None, scale_range=None, color_jitter=None):
        resize = ResizeMultiViewImages(scale=scale if scale_range is None else None, scale_range=scale_range)
        super().__init__(_legacy_image_steps(cameras, backend_args, resize, color_jitter, flip_prob))


@TRANSFORMS.register_module()
class LoadCroppedMultiViewImages(Compose):
    """Compatibility pipeline for saved fixed-crop configurations."""

    def __init__(
        self,
        cameras,
        resize_size,
        crop_size,
        flip_prob=0.0,
        backend_args=None,
        color_jitter=None,
        keep_bottom=False,
        output_size=None,
    ):
        crop = ResizeCropMultiViewImages(resize_size, crop_size, keep_bottom, output_size)
        self.crop_box = crop.crop_box
        super().__init__(_legacy_image_steps(cameras, backend_args, crop, color_jitter, flip_prob))

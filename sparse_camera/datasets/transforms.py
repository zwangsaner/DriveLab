# Copyright (c) OpenMMLab. All rights reserved.
from io import BytesIO

import numpy as np
import torch
from mmcv.transforms import BaseTransform
from mmengine.fileio import get
from PIL import Image, ImageEnhance

from ..geometry.frames import keyframe_lidar2ego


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


class LoadCroppedMultiViewImages(BaseTransform):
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
        if not 0 <= flip_prob <= 1:
            raise ValueError("Expected flip probability in [0, 1].")
        if color_jitter is not None and (len(color_jitter) != 3 or any(not 0 <= s <= 1 for s in color_jitter)):
            raise ValueError("Expected brightness, contrast and saturation strengths in [0, 1].")
        self.cameras = tuple(cameras)
        self.flip_prob = flip_prob
        self.backend_args = backend_args
        self.color_jitter = color_jitter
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

    @staticmethod
    def _resize_view(image, resize_size, crop_box):
        resample = Image.Resampling.BILINEAR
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
        resize_size, crop_box = self.resize_size, self.crop_box
        color_factors = (
            [] if self.color_jitter is None else [np.random.uniform(1 - s, 1 + s) for s in self.color_jitter]
        )
        for camera in self.cameras:
            info = results["images"][camera]
            path = info["img_path"]
            with Image.open(BytesIO(get(path, backend_args=self.backend_args))) as src:
                width, height = src.size
                img = self._resize_view(src.convert("RGB"), resize_size, crop_box)
            # PIL resamples pixel centres: u' = sx * (u + 0.5) - 0.5.
            sx, sy = resize_size[0] / width, resize_size[1] / height
            affine = np.eye(4, dtype=np.float32)
            affine[0, 0], affine[1, 1] = sx, sy
            affine[0, 3], affine[1, 3] = (sx - 1) / 2, (sy - 1) / 2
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

        results.update(
            img=images,
            img_path=paths,
            img_shape=view_shapes[0],
            num_views=len(images),
            view_shapes=np.asarray(view_shapes),
            lidar2img=np.stack(projections),
            img_aug_matrix=np.stack(affines),
        )
        results.setdefault("lidar_aug_matrix", np.eye(4, dtype=np.float32))
        return results

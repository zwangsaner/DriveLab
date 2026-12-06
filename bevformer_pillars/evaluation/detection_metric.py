# Copyright (c) OpenMMLab. All rights reserved.
from copy import copy
from pathlib import Path

import mmengine
import numpy as np
import torch
from mmengine.registry import METRICS
from nuscenes import NuScenes
from nuscenes.eval.common.data_classes import EvalBoxes
from nuscenes.eval.common.loaders import add_center_dist, filter_eval_boxes, load_gt
from nuscenes.eval.detection.data_classes import DetectionBox
from nuscenes.eval.detection.evaluate import DetectionEval
from pyquaternion import Quaternion

from mmdet3d.evaluation.metrics import NuScenesMetric
from mmdet3d.structures import LiDARInstance3DBoxes

_MOVING_ATTRIBUTES = dict.fromkeys(
    ("car", "construction_vehicle", "bus", "truck", "trailer"), "vehicle.moving"
) | dict.fromkeys(("bicycle", "motorcycle"), "cycle.with_rider")
_STATIONARY_ATTRIBUTES = {"pedestrian": "pedestrian.standing", "bus": "vehicle.stopped"}


def _rotate_orientations(rotation, orientations):
    """Left-multiply a batch of nuScenes (w, x, y, z) quaternions."""
    w, x, y, z = rotation.elements
    matrix = np.array([[w, -x, -y, -z], [x, w, -z, y], [y, z, w, -x], [z, -y, x, w]])
    return matrix @ orientations


class _InMemoryDetectionEval(DetectionEval):
    """Initialize the official scorer with the same boxes its JSON loader returns."""

    def __init__(self, nusc, config, eval_set, predictions, meta, output_dir):
        self.cfg = config
        self.nusc = nusc
        self.eval_set = eval_set
        self.meta = meta
        self.output_dir = output_dir
        self.verbose = False

        for boxes in predictions.boxes.values():
            assert (
                len(boxes) <= config.max_boxes_per_sample
            ), f"Only <= {config.max_boxes_per_sample} boxes per sample allowed!"
        ground_truth = load_gt(nusc, eval_set, DetectionBox)
        assert set(predictions.sample_tokens) == set(
            ground_truth.sample_tokens
        ), "Samples in split don't match predictions."
        self.gt_boxes = self._filter_boxes(ground_truth)
        self.pred_boxes = self._filter_boxes(predictions)
        self.sample_tokens = ground_truth.sample_tokens

    def _filter_boxes(self, boxes):
        # The devkit infers the box type from the first nonempty sample.
        if not any(boxes.boxes.values()):
            return boxes
        return filter_eval_boxes(self.nusc, add_center_dist(self.nusc, boxes), self.cfg.class_range)


@METRICS.register_module()
class EgoNuScenesMetric(NuScenesMetric):
    """Export key-ego boxes in the official nuScenes detection format."""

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
        values[:, :3] = boxes.gravity_center.double() @ values.new_tensor(aug2global[:3, :3]).T + values.new_tensor(
            aug2global[:3, 3] - origin
        )
        # BEV augmentation has a single uniform scale, including height.
        values[:, 3:6] /= np.linalg.norm(aug[:3, 2])
        values[:, 2] -= 0.5 * values[:, 5]
        # Target yaw and velocity are projections of global horizontal vectors
        # into augmented ego XY. Invert that projection even on banked roads.
        to_world_xy = values.new_tensor(np.linalg.inv(bev2global[:2, :2] @ aug[:2, :2].T))
        yaw = boxes.yaw.double()
        heading = torch.stack((yaw.cos(), yaw.sin()), dim=1) @ to_world_xy
        values[:, 6] = torch.atan2(heading[:, 1], heading[:, 0])
        if boxes.box_dim >= 9:
            values[:, 7:9] = boxes.tensor[:, 7:9].double() @ to_world_xy
        return boxes.new_box(values)

    def _aligned_results(self, results):
        for result in results:
            info = self.data_infos[result["sample_idx"]]
            ego2global = np.asarray(info["ego2global"], dtype=np.float64)
            aug = np.asarray(result.get("lidar_aug_matrix", np.eye(4)), dtype=np.float64)
            pred = copy(result["pred_instances_3d"])
            pred["bboxes_3d"] = self._world_aligned_boxes(
                pred["bboxes_3d"],
                ego2global @ result["bev2ego"],
                aug,
                ego2global[:3, 3],
            )
            # Apply the nuScenes class radius in the true LiDAR-time ego frame.
            aligned2ego = np.eye(4)
            aligned2ego[:3, :3] = np.linalg.inv(ego2global[:3, :3])
            yield dict(result, pred_instances_3d=pred), dict(info, lidar_points=dict(lidar2ego=aligned2ego))

    def format_results(self, results, classes, jsonfile_prefix=None):
        formatter = copy(self)
        formatter.data_infos = {}
        prepared = []
        for result, info in self._aligned_results(results):
            prepared.append(result)
            formatter.data_infos[result["sample_idx"]] = info
        return NuScenesMetric.format_results(formatter, prepared, classes, jsonfile_prefix)

    def _format_lidar_bbox(self, results, sample_idx_list, classes=None, jsonfile_prefix=None):
        annotations = {}
        for index, detection in zip(sample_idx_list, results):
            info = self.data_infos[index]
            annotations[info["token"]] = self._lidar_annotations(info, detection, classes)
        return self._write_submission(annotations, jsonfile_prefix)

    def _write_submission(self, annotations, jsonfile_prefix):
        output = Path(jsonfile_prefix) / "results_nusc.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        mmengine.dump(dict(meta=self.modality, results=annotations), str(output))
        return str(output)

    def _lidar_annotations(self, info, detection, classes):
        boxes = detection["bboxes_3d"]
        if len(boxes) == 0:
            return []

        lidar2ego = np.asarray(info["lidar_points"]["lidar2ego"])
        ego2global = np.asarray(info["ego2global"])
        to_ego = Quaternion(matrix=lidar2ego, rtol=1e-5, atol=1e-7)
        to_global = Quaternion(matrix=ego2global, rtol=1e-5, atol=1e-7)
        # np.dot in Box.rotate packs pyquaternion's strided 3x3 matrices.
        ego_rotation = np.ascontiguousarray(to_ego.rotation_matrix)
        global_rotation = np.ascontiguousarray(to_global.rotation_matrix)
        centers = boxes.gravity_center.numpy()
        dims = boxes.dims.numpy()
        assert not (np.isnan(centers).any() or np.isnan(dims).any()), "Invalid nuScenes box center or size"
        labels = detection["labels_3d"].numpy()
        if (labels < 0).any() or (labels >= len(classes)).any():
            raise ValueError("Prediction labels must index a class in the dataset metadata.")
        names = np.asarray(classes)[labels]
        class_range = self.eval_detection_configs.class_range
        max_range = np.fromiter((class_range[name] for name in names.tolist()), dtype=np.float64, count=len(names))

        # Batched matrix-vector products keep the two devkit rotations and the
        # intervening ego-plane range check in their original evaluation order.
        ego_centers = (ego_rotation @ centers[..., None])[..., 0] + lidar2ego[:3, 3]
        ego_xy = ego_centers[:, :2]
        radius = np.sqrt((ego_xy[:, None, :] @ ego_xy[..., None]).ravel())
        keep = radius <= max_range
        centers = (global_rotation @ ego_centers[keep, :, None])[..., 0] + ego2global[:3, 3]
        sizes = dims[keep][:, [1, 0, 2]]
        # nuScenes requires planar velocity even for heads that only predict seven box fields.
        velocities = np.zeros((len(centers), 3), dtype=np.float64)
        if boxes.box_dim >= 9:
            velocities[:, :2] = boxes.tensor.numpy()[keep, 7:9]
        elif boxes.box_dim != 7:
            raise ValueError("Expected seven box fields or both planar velocity components.")
        velocities = (global_rotation @ (ego_rotation @ velocities[..., None]))[:, :2, 0]
        moving = np.sqrt(velocities[:, 0] ** 2 + velocities[:, 1] ** 2) > 0.2
        half_yaw = boxes.yaw.numpy()[keep].astype(np.float64) * 0.5
        yaw_quats = np.zeros((len(half_yaw), 4, 1))
        yaw_quats[:, 0, 0] = np.cos(half_yaw)
        yaw_quats[:, 3, 0] = np.sin(half_yaw)
        rotations = _rotate_orientations(to_global, _rotate_orientations(to_ego, yaw_quats))[..., 0]
        rows = zip(
            centers.tolist(),
            sizes.tolist(),
            rotations.tolist(),
            velocities.tolist(),
            names[keep].tolist(),
            detection["scores_3d"].numpy()[keep].tolist(),
            moving,
        )
        annotations = []
        for center, size, rotation, velocity, name, score, moves in rows:
            attributes = _MOVING_ATTRIBUTES if moves else _STATIONARY_ATTRIBUTES
            annotations.append(
                dict(
                    sample_token=info["token"],
                    translation=center,
                    size=size,
                    rotation=rotation,
                    velocity=velocity,
                    detection_name=name,
                    detection_score=score,
                    attribute_name=attributes.get(name, self.DefaultAttribute[name]),
                )
            )
        return annotations

    def _prediction_boxes(self, results, classes, output_dir):
        predictions = EvalBoxes()
        submission = {} if output_dir is not None else None
        for result, info in self._aligned_results(results):
            annotations = self._lidar_annotations(info, result["pred_instances_3d"], classes)
            token = info["token"]
            predictions.boxes[token] = [DetectionBox.deserialize(box) for box in annotations]
            if submission is not None:
                submission[token] = annotations
        if submission is not None:
            self._write_submission(submission, output_dir)
        return predictions

    def compute_metrics(self, results):
        result_name = "pred_instances_3d"
        heads = [key for key in results[0] if not key.startswith("_") and "pred" in key and "3d" in key]
        if (
            self.format_only
            or heads != [result_name]
            or type(results[0][result_name]["bboxes_3d"]) is not LiDARInstance3DBoxes
        ):
            return super().compute_metrics(results)

        classes = self.dataset_meta["classes"]
        self.version = self.dataset_meta["version"]
        self.data_infos = mmengine.load(self.ann_file, backend_args=self.backend_args)["data_list"]
        output_dir = Path(self.jsonfile_prefix) / result_name if self.jsonfile_prefix is not None else None
        predictions = self._prediction_boxes(results, classes, output_dir)
        if not self.metrics:
            return {}
        nusc = NuScenes(version=self.version, dataroot=self.data_root, verbose=False)
        split = {"v1.0-mini": "mini_val", "v1.0-trainval": "val"}[self.version]
        evaluator = _InMemoryDetectionEval(
            nusc, self.eval_detection_configs, split, predictions, self.modality, output_dir
        )
        if output_dir is None:
            metrics, _ = evaluator.evaluate()
            summary = metrics.serialize()
        else:
            summary = evaluator.main(render_curves=False)

        prefix = f"{result_name}_NuScenes"
        detail = {f"{prefix}/NDS": summary["nd_score"], f"{prefix}/mAP": summary["mean_ap"]}
        for name in classes:
            for distance, ap in summary["label_aps"][name].items():
                detail[f"{prefix}/{name}_AP_dist_{distance}"] = float(f"{ap:.4f}")
            for error, value in summary["label_tp_errors"][name].items():
                detail[f"{prefix}/{name}_{error}"] = float(f"{value:.4f}")
        for error, value in summary["tp_errors"].items():
            detail[f"{prefix}/{self.ErrNameMapping[error]}"] = float(f"{value:.4f}")
        return detail

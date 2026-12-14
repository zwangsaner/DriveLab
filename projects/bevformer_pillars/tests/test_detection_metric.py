# Copyright (c) OpenMMLab. All rights reserved.
import json
from pathlib import Path

import mmengine
import numpy as np
import nuscenes
import nuscenes.eval.detection.evaluate as devkit
import pytest
import torch
from nuscenes.eval.common.data_classes import EvalBoxes
from nuscenes.eval.common.loaders import load_prediction
from nuscenes.eval.detection.data_classes import DetectionBox

from mmdet3d.evaluation.metrics import NuScenesMetric
from mmdet3d.structures import LiDARInstance3DBoxes
from projects.bevformer_pillars.evaluation import detection_metric
from projects.bevformer_pillars.evaluation.detection_metric import EgoNuScenesMetric


def prediction(index, rows, labels):
    return dict(
        sample_idx=index,
        bev2ego=np.eye(4),
        pred_instances_3d=dict(
            bboxes_3d=LiDARInstance3DBoxes(torch.tensor(rows).reshape(-1, 9), box_dim=9),
            labels_3d=torch.tensor(labels, dtype=torch.long),
            scores_3d=torch.linspace(0.9, 0.5, len(rows)),
        ),
    )


def test_batched_submission_keeps_range_attributes_and_empty_samples(tmp_path):
    classes = ["bus", "bicycle", "pedestrian", "barrier"]
    metric = EgoNuScenesMetric(data_root=str(tmp_path), ann_file="unused")
    metric.data_infos = [dict(token=name, ego2global=np.eye(4)) for name in ("first", "empty")]
    below = np.nextafter(np.float32(0.2), np.float32(0))
    outside = np.nextafter(np.float32(50), np.float32(51))
    rows = [
        [x, 0, 0, 4, 2, 1, yaw, v, 0]
        for x, yaw, v in [(50, 3.1, below), (outside, 0, 1), (3, -3.1, 0.21), (5, 0, 1), (9, 0.5, 0), (6, -1, 3)]
    ]
    results = [prediction(0, rows, [0, 0, 0, 1, 2, 3]), prediction(1, [], [])]
    files, _ = metric.format_results(results, classes, tmp_path)
    payload = json.loads(Path(files["pred_instances_3d"]).read_text())
    assert payload["meta"] == metric.modality
    assert payload["results"]["empty"] == []
    boxes = payload["results"]["first"]
    assert [box["translation"][0] for box in boxes] == [50, 3, 5, 9, 6]
    assert [box["attribute_name"] for box in boxes] == [
        "vehicle.stopped",
        "vehicle.moving",
        "cycle.with_rider",
        "pedestrian.standing",
        "",
    ]
    loaded, _ = load_prediction(
        files["pred_instances_3d"], metric.eval_detection_configs.max_boxes_per_sample, DetectionBox
    )
    assert metric._prediction_boxes(results, classes, None) == loaded


def test_submission_without_velocity_uses_zero_speed(tmp_path):
    metric = EgoNuScenesMetric(data_root=str(tmp_path), ann_file="unused")
    metric.data_infos = [dict(token="frame", ego2global=np.eye(4))]
    result = prediction(0, [[1, 2, 0, 4, 2, 1, 0.4, 3, 1]], [0])
    pred = result["pred_instances_3d"]
    pred["bboxes_3d"] = LiDARInstance3DBoxes(pred["bboxes_3d"].tensor[:, :7], box_dim=7)
    files, _ = metric.format_results([result], ["car"], tmp_path)
    loaded, _ = load_prediction(files["pred_instances_3d"], 500, DetectionBox)
    assert loaded == metric._prediction_boxes([result], ["car"], None)
    box, = loaded["frame"]
    assert box.velocity == (0.0, 0.0)
    assert box.attribute_name == "vehicle.parked"


def test_submission_looks_up_only_predicted_classes(tmp_path):
    metric = EgoNuScenesMetric(data_root=str(tmp_path), ann_file="unused")
    metric.data_infos = [dict(token="frame", ego2global=np.eye(4))]
    result = prediction(0, [[1, 2, 0, 4, 2, 1, 0.4, 0, 0]], [0])
    boxes = metric._prediction_boxes([result], ["car", "unused"], None)
    assert boxes["frame"][0].detection_name == "car"
    result["pred_instances_3d"]["labels_3d"][0] = -1
    with pytest.raises(ValueError, match="label"):
        metric._prediction_boxes([result], ["car"], None)


def test_memory_and_exported_metrics_match_official_file_evaluation(tmp_path, monkeypatch):
    infos = [dict(token=name, ego2global=np.eye(4)) for name in ("first", "empty")]
    ann_file = tmp_path / "infos.pkl"
    mmengine.dump(dict(data_list=infos), ann_file)
    classes = ["car"]
    results = [prediction(0, [[1, 2, 0, 4, 2, 2, 0.1, 0, 0]], [0]), prediction(1, [], [])]

    class Tables:
        def __init__(self, **kwargs):
            pass

        def get(self, table, token):
            return {
                "sample": {"data": {"LIDAR_TOP": "lidar"}, "anns": []},
                "sample_data": {"ego_pose_token": "pose"},
                "ego_pose": {"translation": [0, 0, 0]},
            }[table]

    def load_gt(nusc, split, box_cls, verbose=False):
        assert split == "mini_val"
        gt = EvalBoxes()
        gt.add_boxes(
            "first",
            [
                box_cls(
                    sample_token="first",
                    translation=(1, 2, 1),
                    size=(2, 4, 2),
                    rotation=(1, 0, 0, 0),
                    attribute_name="vehicle.parked",
                    num_pts=3,
                )
            ],
        )
        gt.add_boxes("empty", [])
        return gt

    monkeypatch.setattr(nuscenes, "NuScenes", Tables)
    monkeypatch.setattr(detection_metric, "NuScenes", Tables)
    monkeypatch.setattr(devkit, "load_gt", load_gt)
    monkeypatch.setattr(detection_metric, "load_gt", load_gt)
    metric = EgoNuScenesMetric(
        data_root=str(tmp_path), ann_file=str(ann_file), format_only=True, jsonfile_prefix=str(tmp_path / "reference")
    )
    metric.dataset_meta = dict(classes=classes, version="v1.0-mini")
    assert metric.compute_metrics(results) == {}
    reference = tmp_path / "reference" / "pred_instances_3d"
    expected = NuScenesMetric._evaluate_single(metric, str(reference / "results_nusc.json"), classes=classes)

    def unexpected(*args, **kwargs):
        pytest.fail("Prediction JSON I/O on the in-memory evaluation path")

    monkeypatch.setattr(devkit, "load_prediction", unexpected)
    metric.format_only = False
    metric.jsonfile_prefix = None
    with monkeypatch.context() as patch:
        patch.setattr(metric, "_write_submission", unexpected)
        assert metric.compute_metrics(results) == expected
    metric.jsonfile_prefix = str(tmp_path / "export")
    assert metric.compute_metrics(results) == expected
    exported = tmp_path / "export" / "pred_instances_3d"
    for filename in ["results_nusc.json", "metrics_details.json"]:
        assert (exported / filename).read_bytes() == (reference / filename).read_bytes()
    summaries = [json.loads((folder / "metrics_summary.json").read_text()) for folder in (exported, reference)]
    for summary in summaries:
        summary.pop("eval_time")
    np.testing.assert_equal(summaries[0], summaries[1])

    metric.jsonfile_prefix = None
    empty = metric.compute_metrics([prediction(0, [], []), prediction(1, [], [])])
    assert empty["pred_instances_3d_NuScenes/mAP"] == 0.0
    with pytest.raises(AssertionError, match="Samples in split"):
        metric.compute_metrics(results[:1])
    metric.eval_detection_configs.max_boxes_per_sample = 0
    with pytest.raises(AssertionError, match="boxes per sample"):
        metric.compute_metrics(results)

    metric.eval_detection_configs.max_boxes_per_sample = 500
    empty_gt = EvalBoxes()
    for info in infos:
        empty_gt.add_boxes(info["token"], [])
    monkeypatch.setattr(detection_metric, "load_gt", lambda *args: empty_gt)
    assert metric.compute_metrics(results)["pred_instances_3d_NuScenes/mAP"] == 0.0

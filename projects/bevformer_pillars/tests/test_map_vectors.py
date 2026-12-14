# Copyright (c) OpenMMLab. All rights reserved.
import json

import numpy as np
import pytest
import torch

from projects.bevformer_pillars.datasets.map_data import LoadNuScenesMapVectors
from projects.bevformer_pillars.evaluation.map_metric import VectorMapMetric
from projects.bevformer_pillars.models.heads.map_head import (
    MapTRv2Head,
    _point_orders,
)
from projects.bevformer_pillars.tests.helpers import BEV_RANGE, ROI


@pytest.mark.parametrize("roll", [0, 0.15])
def test_nuscenes_vectors_in_augmented_asymmetric_roi(tmp_path, roll):
    # Compose a nontrivial ego pose, sensor translation, flip, scale and
    # translation. The raw divider is entirely outside the front boundary.
    ego = np.array(
        [
            [0.0, -1.0, 0.0, 100.0],
            [1.0, 0.0, 0.0, 200.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    lidar = np.eye(4)
    c, s = np.cos(roll), np.sin(roll)
    lidar[1:3, 1:3] = [[c, -s], [s, c]]
    lidar[0, 3] = 1.0
    tables = dict(
        node=[],
        line=[],
        polygon=[],
        lane=[],
        road_segment=[],
        ped_crossing=[],
        lane_divider=[],
        road_divider=[],
    )

    def record(label, vertices):
        ids = []
        for x, y in vertices:
            token = str(len(tables["node"]))
            wx, wy = (ego @ lidar @ [x, y, 0.0, 1.0])[:2]
            tables["node"].append(dict(token=token, x=wx, y=wy))
            ids.append(token)
        if label == "road_divider":
            tables["line"].append(dict(token=label, node_tokens=ids))
            tables[label].append(dict(line_token=label))
        else:
            tables["polygon"].append(
                dict(token=label, exterior_node_tokens=ids, holes=[])
            )
            tables[label].append(dict(polygon_token=label))

    record("road_divider", [(2.0, 81.0), (2.0, 85.0)])
    record("ped_crossing", [(5, 40), (7, 40), (7, 44), (5, 44)])
    record("road_segment", [(-300, -300), (300, -300), (300, 300), (-300, 300)])
    folder = tmp_path / "maps" / "expansion"
    folder.mkdir(parents=True)
    (folder / "test-city.json").write_text(json.dumps(tables))
    version = tmp_path / "v1.0-mini"
    version.mkdir()
    for name, records in [
        ("sample", [dict(token="frame", scene_token="scene")]),
        ("scene", [dict(token="scene", log_token="log")]),
        ("log", [dict(token="log", location="test-city")]),
    ]:
        (version / f"{name}.json").write_text(json.dumps(records))
    loader = LoadNuScenesMapVectors(
        tmp_path, ROI, 5, "v1.0-mini", BEV_RANGE, (100, 184)
    )
    data = dict(token="frame", ego2global=ego, lidar_points=dict(lidar2ego=lidar))
    assert loader.annotations(data)[0].labels.tolist() == [1]
    aug = np.diag([-2.0, 2.0, 2.0, 1.0])
    aug[:2, 3] = [5.0, -87.0]
    data["lidar_aug_matrix"] = aug
    gt, mask = loader.annotations(data)
    assert gt.labels.tolist() == [0, 1]
    assert gt.closed.tolist() == [False, True]
    np.testing.assert_allclose(gt.points[0, :, 0], 1.0, atol=1e-5)
    np.testing.assert_allclose(gt.points[0, :, 1], np.linspace(75, 80, 5))
    assert mask.shape == (184, 100) and mask[175:, 51].all()
    ego_data = dict(data, bev_frame="ego", bev2ego=lidar, lidar2ego=np.eye(4))
    ego_gt, ego_mask = loader.annotations(ego_data)
    np.testing.assert_array_equal(ego_gt.points, gt.points)
    np.testing.assert_array_equal(ego_mask, mask)
    aug[0, 3] = 10000.0
    empty, mask = loader.annotations(data)
    assert empty.points.shape == (0, 5, 2) and not mask.any()


def test_map_vectors_and_auxiliary_mask_share_grid_edges(tmp_path):
    # These dividers are separated in y so each raster column is unambiguous.
    xs = [
        -1e-15,
        np.nextafter(15.0, -np.inf),
        np.nextafter(np.float32(15), np.float32(0)).item(),
        30.0,
    ]
    tables = dict(
        node=[],
        line=[],
        polygon=[],
        lane=[],
        road_segment=[],
        ped_crossing=[],
        lane_divider=[],
        road_divider=[],
    )
    for j, x in enumerate(xs):
        ids = [f"{j}a", f"{j}b"]
        for k, token in enumerate(ids):
            tables["node"].append(dict(token=token, x=x, y=3 * j + k))
        tables["line"].append(dict(token=str(j), node_tokens=ids))
        tables["road_divider"].append(dict(line_token=str(j)))
    folder = tmp_path / "maps" / "expansion"
    folder.mkdir(parents=True)
    (folder / "test.json").write_text(json.dumps(tables))
    loader = LoadNuScenesMapVectors(
        tmp_path, ROI, 5, bev_grid_range=BEV_RANGE, bev_shape=(100, 184)
    )
    gt, mask = loader.annotations(
        dict(map_location="test", ego2global=np.eye(4), lidar2ego=np.eye(4))
    )
    for points in gt.points:
        j = int(points[:, 1].min() / 3)
        expected_columns = [[49], [75], [74], []][j]
        assert np.flatnonzero(mask[50 + 5 * j]).tolist() == expected_columns
        assert points[0, 0].item() == np.float32(xs[j])
    assert len(gt) == 4


def test_decoupled_map_queries_and_point_permutations():
    torch.manual_seed(17)
    head = MapTRv2Head(
        4,
        ROI,
        BEV_RANGE,
        num_points=5,
        embed_dims=16,
        num_heads=4,
        num_layers=2,
        num_one2one=3,
        num_one2many=4,
        dropout=0.0,
    ).eval()
    bev = torch.randn(2, 4, 10, 18)
    captured = []

    def capture(module, args, kwargs):
        captured.append((kwargs["spatial_shapes"], kwargs["reference_points"]))

    hook = head.layers[0].cross_attn.register_forward_pre_hook(
        capture, with_kwargs=True
    )
    with torch.no_grad():
        head.reference.weight.zero_()
        head.reference.bias.zero_()
        primary = head(bev, with_aux=False)
        head.instance_embed.weight[3:].mul_(9)
        auxiliary = head(bev, with_aux=True)
    hook.remove()
    assert captured[0][0].tolist() == [[18, 10]]
    torch.testing.assert_close(
        captured[0][1][0, 0, 0], torch.tensor([0.5, 55.0 / 110.4])
    )
    torch.testing.assert_close(primary["logits"], auxiliary["logits"][:, :, :3])
    torch.testing.assert_close(primary["points"], auxiliary["points"][:, :, :3])
    hook = head.classifiers[0].register_forward_hook(lambda *_: pytest.fail("Inference ran an intermediate classifier"))
    with torch.no_grad():
        predictions = head.predict(bev)
    hook.remove()
    for logits, points, pred in zip(primary["logits"][-1], primary["points"][-1], predictions, strict=True):
        scores, ids = logits.sigmoid().flatten().topk(len(pred))
        torch.testing.assert_close(pred.scores, scores)
        torch.testing.assert_close(pred.labels, ids % head.num_classes)
        torch.testing.assert_close(pred.points, points[ids // head.num_classes] * head.span + head.origin)

    ring = torch.tensor([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]])
    line = torch.tensor([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]])
    orders, groups = _point_orders(
        torch.stack((ring, line)), torch.tensor([True, False])
    )
    assert orders.shape == (10, 5, 2)
    assert [(indices.tolist(), count) for indices, count, _ in groups] == [([1], 2), ([0], 8)]
    pred = torch.stack((ring[[2, 1, 0, 3, 2]], line.flip(0)))
    rows, labels, target = head._match(
        torch.zeros(2, 3), pred, torch.tensor([1, 2]), orders, groups, 1
    )
    assert labels.tolist() == [1, 2]
    torch.testing.assert_close(pred[rows], target)


def test_vector_ap_distance_thresholds(tmp_path):
    metric = VectorMapMetric(tmp_path, ROI)
    line = np.array([[[0.0, 0.0], [10.0, 0.0]]])
    empty = np.empty((0, 2, 2))
    results = [
        (np.array([0.9]), np.array([0]), line + [0.0, 0.75], np.array([0]), line),
        (np.array([]), np.array([]), empty, np.array([]), empty),
    ]
    ap = metric.compute_metrics(results)
    assert ap["divider/AP@0.5m"] == 0.0
    assert ap["divider/AP@1m"] == 1.0
    assert ap["mAP"] == pytest.approx(2 / 3)

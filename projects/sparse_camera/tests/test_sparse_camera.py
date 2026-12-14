"""End-to-end sparse camera contracts on a reduced image and query budget."""

import numpy as np
import pytest
import torch
from mmengine.config import Config
from mmengine.registry import DATASETS, MODELS, TRANSFORMS
from mmengine.structures import InstanceData

from mmdet3d.structures import Det3DDataSample, LiDARInstance3DBoxes
from projects.sparse_camera.engine.task_runner import configure_task_data
from projects.sparse_camera.models.heads.sparse_blocks import SparseBlockHead
from projects.sparse_camera.models.heads.sparse_camera import box_seeds
from projects.sparse_camera.models.sparse_camera import aligned_projection
from projects.sparse_camera.tools.export_sparse_camera import CONFIG, CameraGraph


def _config():
    cfg = Config.fromfile(CONFIG)
    cfg.model.bbox_head.prior_path = cfg.model.occ_head.prior_path = None
    return cfg


def _small_model():
    cfg = configure_task_data(_config())
    cfg.model.update(backbone_depth=18, backbone_weights=None, image_size=(64, 128))
    cfg.model.bbox_head.update(num_queries=32, focus_queries=0)
    cfg.model.map_head.num_queries = 4
    cfg.model.occ_head.num_queries = 64
    return MODELS.build(cfg.model)


def _meta(token="a", prev="", timestamp=1):
    camera = np.array([[1.0, 0, 0, 40], [0, 1.0, 0.0, 32], [0, 0, 0, 1.0]])
    return dict(
        scene_token="scene",
        token=token,
        prev_sample_token=prev,
        timestamp=timestamp,
        ego2global=np.eye(4),
        bev_frame="ego",
        lidar_aug_matrix=np.eye(4),
        ego2img=np.tile(camera, (6, 1, 1)),
        img_aug_matrix=np.tile(np.eye(4), (6, 1, 1)),
        view_shapes=[(64, 128)] * 6,
    )


def test_sparse_pipeline_and_geometry():
    cfg = configure_task_data(_config())
    assert not {"view_transform", "pillar_layer", "fusion_layer"}.intersection(cfg.model)
    assert cfg.model.backbone_depth == 50 and cfg.model.image_size == (256, 704)
    assert (
        cfg.model.bbox_head.point_cloud_range
        == cfg.model.map_head.point_cloud_range
        == [-30.0, -30.0, -1.0, 80.0, 30.0, 5.4]
    )
    assert cfg.model.bbox_head.num_queries == 900 and cfg.model.map_head.num_queries == 64
    det = cfg.model.bbox_head
    xy = box_seeds(det.num_queries, det.point_cloud_range, det.focus_queries, det.focus_xy)
    assert len(xy.unique(dim=0)) == 900
    assert xy[:768, 0].max() > 78 and xy[:768, 0].min() < -28
    assert (xy[768:] >= torch.tensor([-25.0, -15.0])).all() and (xy[768:] < torch.tensor([40.0, 15.0])).all()
    assert cfg.model.occ_head.num_queries == 3200
    target = TRANSFORMS.build(cfg.occ_target)
    assert target.shape == (201, 102, 32)
    assert target.output_grid_range == (-10.2, -10.2, -2.0, 30.0, 10.2, 4.4)
    assert not cfg.val_dataloader.dataset.modality.use_lidar
    assert cfg.test_pipeline[-1]["keys"] == ["img"]
    assert all("Points" not in t.type.__name__ for t in cfg.test_pipeline)
    assert len(cfg.val_evaluator) == 3
    cfg.model.sparse_depth_head = cfg.model.bbox_head = cfg.model.occ_head = None
    single = configure_task_data(cfg)
    assert not single.train_dataloader.dataset.modality.use_lidar
    assert single.train_pipeline[-1]["keys"] == ["img"]
    assert [step.type.__name__ for step in single.train_pipeline] == [
        "LoadCroppedMultiViewImages",
        "ToKeyEgo",
        "LoadNuScenesMapVectors",
        "PackMapDetInputs",
    ]
    assert [metric.type.__name__ for metric in single.val_evaluator] == ["VectorMapMetric"]


def test_depth_training_accepts_nuscenes_sweep_metadata(tmp_path):
    cfg = configure_task_data(_config())
    dataset = DATASETS.build(
        dict(
            cfg.train_dataloader.dataset,
            data_root=str(tmp_path),
            pipeline=[],
            history_pipeline=None,
            with_det_annotations=False,
            lazy_init=True,
        )
    )
    record = dataset.parse_data_info(
        dict(
            images={},
            lidar_points=dict(lidar_path="keyframe.bin", num_pts_feats=5),
            lidar_sweeps=[dict(lidar_points=dict(lidar_path="sweeps/LIDAR_TOP/previous.bin"))],
        )
    )
    assert record["lidar_path"] == str(tmp_path / "samples/LIDAR_TOP/keyframe.bin")
    assert record["lidar_sweeps"][0]["lidar_points"]["lidar_path"] == str(tmp_path / "sweeps/LIDAR_TOP/previous.bin")
    assert all("Sweep" not in step.type.__name__ for step in cfg.train_pipeline)


def test_joint_sparse_training_and_camera_inference():
    model = _small_model().train()
    sample = Det3DDataSample(metainfo=dict(_meta("b", "a", 2), prev_camera_meta=_meta()))
    sample.gt_instances_3d = InstanceData(
        bboxes_3d=LiDARInstance3DBoxes(torch.tensor([[2.0, 1.0, 0.0, 4.0, 2.0, 1.5, 0.0, 1.0, 0.0]]), box_dim=9),
        labels_3d=torch.tensor([0]),
    )
    t = torch.linspace(0, 2 * torch.pi, 20)
    sample.gt_map_vectors = InstanceData(
        points=torch.stack((torch.stack((t, t), -1), torch.stack((t.cos(), t.sin()), -1))),
        closed=torch.tensor([False, True]),
        labels=torch.tensor([0, 1]),
    )
    sample.gt_occ_semantics = torch.full(model.occ_head.shape, 255, dtype=torch.uint8)
    sample.gt_occ_semantics[0:4, 0:4, 0:4] = 0
    sample.gt_occ_semantics[-1, -1, -1] = 8
    images = torch.randn(1, 6, 3, 64, 128)
    scan = torch.tensor([[1.0, 2.0, 1.0, 0.5, 17.0]])
    losses = model(dict(imgs=images, prev_imgs=images, prev_indices=[0], points=[scan]), [sample], mode="loss")
    assert all(any(k.startswith(task) for k in losses) for task in ["det.", "map.", "occ.", "loss_lidar_depth"])
    assert losses["loss_lidar_depth"] > 0 and scan[0, 4] == 17
    assert all(torch.isfinite(loss) for loss in losses.values())
    sum(losses.values()).backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
    model.eval()
    with torch.no_grad():
        first = model(dict(imgs=images), [Det3DDataSample(metainfo=_meta())], mode="predict")[0]
        assert first.pred_instances_3d.bboxes_3d.tensor.shape[1] == 9
        assert first.pred_map_vectors.points.shape == (4, 20, 2)
        assert first.pred_occ_semantics.shape == (201, 102, 32)
        assert model._previous[0]["token"] == "a"
        # A discontinuous sequence must produce the same result as an explicit reset.
        b = Det3DDataSample(metainfo=_meta("b", "wrong", 2))
        result = model(dict(imgs=images), [b], mode="predict")[0].pred_map_vectors.points
        model.reset_history()
        cold = model(dict(imgs=images), [Det3DDataSample(metainfo=b.metainfo)], mode="predict")[0]
        torch.testing.assert_close(result, cold.pred_map_vectors.points)
        p4 = model._previous[1]
        projection = model._previous[2]
        raw = CameraGraph(model)(images[0], projection, p4, projection)
        assert [tuple(x.shape) for x in raw] == [
            (32, 10),
            (32, 10),
            (32,),
            (4, 3),
            (4, 20, 2),
            (64, 3),
            (64,),
            (64, 64),
            (6, 128, 4, 8),
        ]
        streamed = model(dict(imgs=images), [Det3DDataSample(metainfo=_meta("c", "b", 3))], mode="predict")[0]
        torch.testing.assert_close(
            streamed.pred_map_vectors.points, raw[4] * model.map_head.span + model.map_head.origin
        )
        decoded = model.decode_deploy(raw)
        torch.testing.assert_close(decoded["pred_occ_blocks"].indices, streamed.pred_occ_blocks.indices)
        torch.testing.assert_close(decoded["pred_occ_blocks"].labels, streamed.pred_occ_blocks.labels)
        torch.testing.assert_close(decoded["pred_instances_3d"].scores_3d, streamed.pred_instances_3d.scores_3d)
    model.train()
    assert model._previous is None


def test_temporal_projection_direction():
    prev, cur = _meta(), _meta("b", "a", 2)
    cur["ego2global"][0, 3] = 2.0
    prev["lidar_aug_matrix"][1, 1] = -1.0
    projection = aligned_projection(prev, cur, torch.eye(3, 4)[None])
    torch.testing.assert_close(projection[0] @ torch.tensor([1.0, 2.0, 3.0, 1.0]), torch.tensor([3.0, -2.0, 3.0]))


def test_empty_scene_without_depth_supervision():
    model = _small_model().train()
    model.sparse_depth_head = None
    sample = Det3DDataSample(metainfo=_meta())
    sample.gt_instances_3d = InstanceData(
        bboxes_3d=LiDARInstance3DBoxes(torch.empty(0, 9), box_dim=9), labels_3d=torch.empty(0, dtype=torch.long)
    )
    sample.gt_map_vectors = InstanceData(
        points=torch.empty(0, 20, 2), closed=torch.empty(0, dtype=torch.bool), labels=torch.empty(0, dtype=torch.long)
    )
    sample.gt_occ_semantics = torch.zeros(model.occ_head.shape, dtype=torch.uint8)
    losses = model(dict(imgs=torch.randn(1, 6, 3, 64, 128)), [sample], mode="loss")
    assert "loss_lidar_depth" not in losses
    assert losses["occ.d2.loss_presence"] > 0 and losses["occ.loss_semantic"] == 0
    assert all(torch.isfinite(v) for v in losses.values())
    sum(losses.values()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_partial_blocks_unknown_space_and_duplicate_resolution(tmp_path):
    cfg = _config().model.occ_head
    counts = np.zeros((51, 26, 8), np.int64)
    counts[-1, -1, -1] = 42
    np.save(tmp_path / "prior.npy", counts)
    head = SparseBlockHead((64, 128), **dict(cfg, num_queries=64, prior_path=tmp_path / "prior.npy"))
    assert len(head.seed_ids.unique()) == 64
    assert head.seed_ids.max() == counts.size - 1
    edge = head.seed_centres[head.seed_ids.argmax()]
    torch.testing.assert_close(edge, torch.tensor([50.125, 25.25, 7.5]))
    labels = torch.full(head.shape, 255, dtype=torch.uint8)
    labels[200, 101, 31] = 7
    labels[0, 0, 0] = 1
    packed = head._labels(labels)
    assert packed[-1, 7] == 7 and (packed[-1] != 255).sum() == 1
    rows, ids = head._assignment(packed)
    assert len(rows.unique()) == 2 and set(ids.tolist()) == {0, counts.size - 1}
    centres = torch.stack((edge, edge, edge + 1, edge))
    scores = torch.tensor([1.0, 3.0, 9.0, -1.0])
    semantic = torch.zeros(4, 64, 9)
    semantic[0, :, 1] = 10
    semantic[1, 7, 7] = 10
    blocks = head.predict(([(centres, scores)], semantic))
    assert blocks.indices.tolist() == [[50, 25, 7]] and (blocks.labels != 255).sum() == 8
    result = head.evaluation_grid(blocks)
    assert result[-1, -1, -1] == 7 and result.count_nonzero() == 1
    empty = Det3DDataSample()
    empty.gt_occ_semantics = torch.full_like(labels, 255)
    states = [(head.seed_centres, torch.zeros(64))] * 3
    assert all(loss == 0 for loss in head.loss((states, torch.ones(64, 64, 9)), empty).values())
    with pytest.raises(ValueError, match="groups"):
        SparseBlockHead((64, 128), **dict(cfg, num_queries=65))
